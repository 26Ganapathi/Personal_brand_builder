from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from pydantic import BaseModel
from typing import Optional
import os
import uuid
from dotenv import load_dotenv
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.text_splitter import CharacterTextSplitter

# Load environment variables
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("OpenAI API key not found. Please set it in the .env file.")

# Initialize embeddings model
embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)
INDEX_DIR = "faiss_index"

app = FastAPI(title="AI-Powered Expertise Finder")

class IngestText(BaseModel):
    doc_id: Optional[str] = None
    title: Optional[str] = None
    text: str

class QueryRequest(BaseModel):
    query: str
    top_k: Optional[int] = 5

def load_vectorstore():
    if os.path.exists(INDEX_DIR):
        try:
            return FAISS.load_local(INDEX_DIR, embeddings)
        except Exception:
            return None
    return None

vectorstore = load_vectorstore()

def split_text(text, chunk_size=1000, chunk_overlap=200):
    splitter = CharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_text(text)

@app.post("/ingest_text")
async def ingest_text(payload: IngestText):
    global vectorstore
    chunks = split_text(payload.text)
    metadatas = [{"doc_id": payload.doc_id or str(uuid.uuid4()), "title": payload.title or "untitled"} for _ in chunks]
    if vectorstore is None:
        vectorstore = FAISS.from_texts(chunks, embeddings, metadatas=metadatas)
    else:
        vectorstore.add_texts(chunks, metadatas)
    vectorstore.save_local(INDEX_DIR)
    return {"status": "ingested", "chunks": len(chunks)}

@app.post("/ingest_file")
async def ingest_file(file: UploadFile = File(...), title: Optional[str] = Form(None)):
    contents = await file.read()
    try:
        text = contents.decode("utf-8")
    except Exception:
        raise HTTPException(status_code=400, detail="Only plain text files supported in this demo.")
    payload = IngestText(text=text, title=title or file.filename)
    return await ingest_text(payload)

@app.post("/search")
async def search(req: QueryRequest):
    if vectorstore is None:
        raise HTTPException(status_code=404, detail="No data ingested yet.")
    docs_and_scores = vectorstore.similarity_search_with_score(req.query, k=req.top_k)
    results = [
        {"text": doc.page_content, "metadata": doc.metadata, "score": float(score)}
        for doc, score in docs_and_scores
    ]
    return {"query": req.query, "results": results}

@app.get("/status")
def status():
    return {"index_exists": os.path.exists(INDEX_DIR)}
