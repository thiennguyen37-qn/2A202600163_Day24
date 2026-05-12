"""
Lightweight RAG pipeline cho Lab 24 — dùng FAISS (không cần Qdrant).
Wrap Day 18 documents, NVIDIA NIM LLM + embeddings.
"""

import os
import time
from pathlib import Path

from langchain_community.document_loaders import DirectoryLoader, TextLoader
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings

from config import NVIDIA_API_KEY, NVIDIA_BASE_URL, GENERATOR_MODEL, EMBED_MODEL, DATA_DIR


def _get_llm():
    return ChatOpenAI(
        model=GENERATOR_MODEL,
        api_key=NVIDIA_API_KEY,
        base_url=NVIDIA_BASE_URL,
        temperature=0,
        max_tokens=400,
    )


def _get_embeddings():
    return NVIDIAEmbeddings(model=EMBED_MODEL, api_key=NVIDIA_API_KEY)


def load_docs():
    """Load .md files từ Day 18 data dir."""
    loader = DirectoryLoader(DATA_DIR, glob="**/*.md", loader_cls=TextLoader,
                             loader_kwargs={"encoding": "utf-8"})
    return loader.load()


def build_rag():
    """Build FAISS index và trả về retriever + llm."""
    print("Loading documents...")
    docs = load_docs()
    print(f"  {len(docs)} documents loaded")

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_documents(docs)
    print(f"  {len(chunks)} chunks created")

    print("Building FAISS index...")
    embeddings = _get_embeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    print("  Index ready")

    return retriever, _get_llm()


_SYSTEM_PROMPT = (
    "Bạn là trợ lý chỉ trả lời dựa CHÍNH XÁC trên context được cung cấp. "
    "Không suy đoán, không dùng kiến thức ngoài context. "
    "Nếu không có thông tin → trả lời: 'Không tìm thấy thông tin trong tài liệu.' "
    "Trả lời ngắn gọn bằng tiếng Việt."
)


def run_query(question: str, retriever, llm, retries: int = 3) -> tuple[str, list[str], float]:
    """Chạy 1 câu hỏi qua RAG với retry khi gặp lỗi tạm thời (502/503)."""
    import time as _time
    t0 = _time.perf_counter()

    for attempt in range(retries):
        try:
            retrieved = retriever.invoke(question)
            break
        except Exception as e:
            if attempt < retries - 1:
                wait = 2 ** attempt * 3  # 3s, 6s, 12s
                print(f"    Retriever error ({e.__class__.__name__}), retry in {wait}s...")
                _time.sleep(wait)
            else:
                print(f"    Retriever failed after {retries} attempts, using empty context.")
                return "Không tìm thấy thông tin.", [], ((_time.perf_counter() - t0) * 1000)

    contexts = [d.page_content for d in retrieved]
    context_str = "\n\n".join(contexts)
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{context_str}\n\nCâu hỏi: {question}\n\nTrả lời:"},
    ]

    for attempt in range(retries):
        try:
            answer = llm.invoke(messages).content.strip()
            break
        except Exception as e:
            if attempt < retries - 1:
                wait = 2 ** attempt * 3
                print(f"    LLM error ({e.__class__.__name__}), retry in {wait}s...")
                _time.sleep(wait)
            else:
                answer = "Lỗi khi generate answer."

    elapsed = (_time.perf_counter() - t0) * 1000
    return answer, contexts, elapsed
