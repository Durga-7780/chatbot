# ===========================
# main.py  (FastAPI + GROQ RAG)
# ===========================

import os
import uuid
import shutil
import tempfile
import traceback
from pathlib import Path
from typing import List

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

import pdfplumber
import chromadb
from chromadb.config import Settings

from dotenv import load_dotenv
load_dotenv()

# ----------------------------
# ENV VARIABLES
# ----------------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")  # OpenAI embed
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama-3.3-70b-versatile")
PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")

# ----------------------------
# GROQ CLIENT
# ----------------------------
from groq import Groq
groq_client = Groq(api_key=GROQ_API_KEY)

# ----------------------------
# Embedding (OpenAI or SentenceTransformer)
# ----------------------------
USE_SENTENCE_TRANSFORMERS = False

try:
    from openai import OpenAI
    openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
except:
    openai_client = None

try:
    if openai_client is None:
        from sentence_transformers import SentenceTransformer
        embedder = SentenceTransformer("all-MiniLM-L6-v2")
        USE_SENTENCE_TRANSFORMERS = True
except:
    raise Exception("No embedding provider available (OpenAI or SentenceTransformers required).")


# ----------------------------
# Chroma DB
# ----------------------------
client = chromadb.Client(
    Settings(
        persist_directory=PERSIST_DIR,
        allow_reset=True
    )
)


# ----------------------------
# FastAPI App + CORS
# ----------------------------
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # allow all for now
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ----------------------------
# Token / Word Chunking
# ----------------------------
try:
    import tiktoken
    enc = tiktoken.get_encoding("cl100k_base")
    TIKTOKEN_AVAILABLE = True
except:
    TIKTOKEN_AVAILABLE = False


def split_text(text: str, chunk_tokens=800, overlap=200):
    """Split text using tokens if possible, else word-based."""
    if TIKTOKEN_AVAILABLE:
        tokens = enc.encode(text)
        chunks = []
        start = 0
        L = len(tokens)
        while start < L:
            end = min(start + chunk_tokens, L)
            chunks.append(enc.decode(tokens[start:end]))
            start = end - overlap if end - overlap > start else end
        return chunks
    else:
        words = text.split()
        chunk_size = int(chunk_tokens * 0.75)
        over = int(overlap * 0.75)
        chunks = []
        i = 0
        while i < len(words):
            chunks.append(" ".join(words[i:i + chunk_size]))
            i += chunk_size - over
        return chunks


# ----------------------------
# Embedding Function
# ----------------------------
def embed_texts(texts: List[str]) -> List[List[float]]:
    """Embed using OpenAI or sentence-transformers."""
    if not USE_SENTENCE_TRANSFORMERS:
        # OpenAI embeddings
        resp = openai_client.embeddings.create(
            model=EMBED_MODEL,
            input=texts
        )
        data = getattr(resp, "data", resp["data"])
        return [d["embedding"] for d in data]
    else:
        # Local embedding model
        return embedder.encode(texts, normalize_embeddings=True).tolist()


# ----------------------------
# Extract text from PDF
# ----------------------------
def extract_pdf(path: str) -> List[dict]:
    pages = []
    with pdfplumber.open(path) as pdf:
        for i, p in enumerate(pdf.pages, start=1):
            text = p.extract_text() or ""
            if text.strip():
                pages.append({"page": i, "text": text.strip()})
    return pages


# ----------------------------
# Upload & Index
# ----------------------------
@app.post("/api/upload")
async def upload(files: List[UploadFile] = File(...), session_id: str = Form("default")):
    collection_name = f"session_{session_id}"
    chunks_all = []
    indexed_files = []

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            for f in files:
                indexed_files.append(f.filename)

                saved = tmp / f.filename
                with saved.open("wb") as handle:
                    shutil.copyfileobj(f.file, handle)

                # Extract text
                pdf_pages = extract_pdf(str(saved))

                for pg in pdf_pages:
                    page_text = pg["text"]
                    page_num = pg["page"]

                    # Chunking
                    chunks = split_text(page_text)

                    for idx, ch in enumerate(chunks):
                        cid = f"{f.filename}__p{page_num}__c{idx}__{uuid.uuid4().hex[:8]}"
                        chunks_all.append({
                            "id": cid,
                            "text": ch,
                            "metadata": {"source": f.filename, "page": page_num, "chunk": idx}
                        })

        # Embed in batches
        texts = [c["text"] for c in chunks_all]
        batch = 64
        vectors = []

        for i in range(0, len(texts), batch):
            vectors.extend(embed_texts(texts[i:i+batch]))

        # Upsert into Chroma
        collections = [c.name for c in client.list_collections()]
        col = client.get_collection(collection_name) if collection_name in collections else client.create_collection(collection_name)

        col.add(
            ids=[c["id"] for c in chunks_all],
            documents=texts,
            metadatas=[c["metadata"] for c in chunks_all],
            embeddings=vectors
        )

        return {"success": True, "indexed_files": indexed_files}

    except Exception as e:
        traceback.print_exc()
        return JSONResponse({"success": False, "message": str(e)}, status_code=500)


# ----------------------------
# Chat (RAG)
# ----------------------------
@app.post("/api/chat")
async def chat(session_id: str = Form(...), message: str = Form(...), top_k: int = Form(4)):
    try:
        collection_name = f"session_{session_id}"
        collections = [c.name for c in client.list_collections()]
        if collection_name not in collections:
            return JSONResponse({"success": False, "message": "No documents indexed"}, status_code=400)

        col = client.get_collection(collection_name)

        # Embed query
        q_vec = embed_texts([message])[0]

        # Retrieve
        res = col.query(
            query_embeddings=[q_vec],
            n_results=top_k,
            include=["documents", "metadatas"]
        )

        docs = res["documents"][0]
        metas = res["metadatas"][0]

        # Build context
        context_blocks = []
        sources = []

        for md, doc in zip(metas, docs):
            sources.append(md)
            context_blocks.append(f"Source: {md['source']}, page: {md['page']}, chunk: {md['chunk']}\n{doc}")

        context = "\n\n---\n\n".join(context_blocks)

        # RAG prompt
        prompt = f"""
You are a helpful study assistant. 
Use ONLY the context below to answer. 
If answer is not in the context, say "I don't know".

Context:
{context}

Question:
{message}
"""

        # GROQ Chat Completion
        response = groq_client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": "You are an exam-focused AI tutor."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1,
        )

        answer = response.choices[0].message["content"].strip()

        return {"answer": answer, "sources": sources}

    except Exception as e:
        traceback.print_exc()
        return JSONResponse({"success": False, "message": str(e)}, status_code=500)


# ----------------------------
# Uvicorn (if local)
# ----------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=7860, reload=True)

