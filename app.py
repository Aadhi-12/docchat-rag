"""
DocChat · app.py — Streamlit chat UI over your own documents.

    pip install -r requirements.txt
    # put GEMINI_API_KEY=... in .env (default), or set LLM_BACKEND=ollama for fully local
    streamlit run app.py

Upload PDFs in the sidebar (start with your resume + a job description), click Ingest, then chat.
Every answer carries [n] citations and an expandable panel with the exact source chunks.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import streamlit as st

import ingest as ing
import rag

DOCS_DIR = Path("docs")
st.set_page_config(page_title="DocChat · Chat with your documents", page_icon="📄", layout="wide")


# --------------------------------------------------------------------------- helpers
def indexed_count() -> int:
    try:
        return ing.get_collection().count()
    except Exception:
        return 0


def indexed_sources() -> list[str]:
    try:
        col = ing.get_collection()
        got = col.get(include=["metadatas"], limit=10000)
        return sorted({m.get("source", "?") for m in got["metadatas"]})
    except Exception:
        return []


def run_ingest(paths: list[Path], size: int, overlap: int, reset: bool) -> str:
    records: list[dict] = []
    for p in paths:
        records.extend(ing.read_pdf(p) if p.suffix.lower() == ".pdf" else ing.read_text(p))
    if not records:
        return "No extractable text found. Scanned PDFs need OCR first."
    chunks = ing.chunk(records, size, overlap)
    embedder = rag._embedder()                       # same model as retrieval - never mix models
    vectors = embedder.encode([c["text"] for c in chunks], normalize_embeddings=True, batch_size=64)
    col = ing.get_collection(reset=reset)
    for i in range(0, len(chunks), 256):
        part = chunks[i:i + 256]
        col.upsert(
            ids=[c["id"] for c in part],
            documents=[c["text"] for c in part],
            metadatas=[{"source": c["source"], "page": c["page"]} for c in part],
            embeddings=[v.tolist() for v in vectors[i:i + 256]],
        )
    rag._collection.cache_clear()                    # so the new collection is picked up
    return f"Indexed {len(records)} page(s) into {len(chunks)} chunks. Collection now holds {col.count()}."


# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("📄 DocChat")
    st.caption("RAG over your own PDFs — local embeddings, cited answers.")

    uploads = st.file_uploader("Add documents", type=["pdf", "txt", "md"], accept_multiple_files=True)
    col_a, col_b = st.columns(2)
    chunk_size = col_a.number_input("chunk size", 200, 3000, 800, step=100)
    overlap = col_b.number_input("overlap", 0, 500, 120, step=20)
    reset_first = st.checkbox("Replace existing index", value=False)

    if st.button("Ingest documents", type="primary", disabled=not uploads):
        DOCS_DIR.mkdir(exist_ok=True)
        saved = []
        for up in uploads:
            dest = DOCS_DIR / up.name
            dest.write_bytes(up.getbuffer())
            saved.append(dest)
        with st.spinner("Chunking and embedding (first run downloads the 80 MB model)…"):
            st.success(run_ingest(saved, int(chunk_size), int(overlap), reset_first))

    st.divider()
    st.subheader("Index")
    n = indexed_count()
    st.metric("chunks indexed", n)
    sources = indexed_sources()
    only = st.selectbox("Search in", ["all documents"] + sources) if sources else "all documents"
    if sources:
        st.caption("· " + "  ·  ".join(sources))

    st.divider()
    top_k = st.slider("top-k passages", 2, 10, 4)
    backend_names = ["gemini", "groq", "ollama"]
    current = os.environ.get("LLM_BACKEND", "gemini").lower()
    backend = st.selectbox("LLM backend", backend_names,
                           index=backend_names.index(current) if current in backend_names else 0)
    key_env = rag.BACKENDS[backend]["key_env"]
    key_ok = bool(rag.get_key(key_env)) or backend == "ollama"
    st.caption("🔑 LLM ready" if key_ok else
               f"No {key_env} — retrieval still works, answers are skipped. "
               "Add it to .env (free key: aistudio.google.com/apikey).")

    if st.button("Clear index"):
        rag._collection.cache_clear()
        shutil.rmtree(ing.DB_DIR, ignore_errors=True)
        st.session_state.messages = []
        st.rerun()

# --------------------------------------------------------------------------- main
st.title("Chat with your documents")
if indexed_count() == 0:
    st.info("Upload a PDF in the sidebar and click **Ingest documents** to begin.\n\n"
            "**Suggested first two documents: your own resume, and a job description you actually want.** "
            "Then ask: *“Which requirements in the JD are not covered by the resume?”*")

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("hits"):
            with st.expander(f"📚 {len(m['hits'])} source passages"):
                for i, h in enumerate(m["hits"], 1):
                    st.markdown(f"**[{i}] {h['source']} · page {h['page']}** · similarity `{h['similarity']}`")
                    st.text(h["text"][:1200])
                    st.divider()

if q := st.chat_input("Ask something about your documents…"):
    st.session_state.messages.append({"role": "user", "content": q})
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        if indexed_count() == 0:
            reply, hits = "No documents indexed yet — upload something in the sidebar first.", []
        else:
            with st.spinner("Retrieving and answering…"):
                out = rag.answer(q, k=int(top_k),
                                 source=None if only == "all documents" else only,
                                 backend=backend)
            reply, hits = out["answer"], out["hits"]
        st.markdown(reply)
        if hits:
            with st.expander(f"📚 {len(hits)} source passages"):
                for i, h in enumerate(hits, 1):
                    st.markdown(f"**[{i}] {h['source']} · page {h['page']}** · similarity `{h['similarity']}`")
                    st.text(h["text"][:1200])
                    st.divider()
    st.session_state.messages.append({"role": "assistant", "content": reply, "hits": hits})
