"""
DocChat · rag.py
Retrieval + prompt assembly + LLM call, with citations.

CLI:
    python rag.py "What is the notice period after confirmation?"
    python rag.py --retrieve-only "notice period"      # no LLM, no key needed
    python rag.py -k 6 --source resume.pdf "which projects mention deployment?"

Backends (set LLM_BACKEND):
    gemini (default) -- Google AI Studio, https://aistudio.google.com/apikey,
                        needs GEMINI_API_KEY (put it in .env)
    groq             -- free tier, https://console.groq.com/keys, needs GROQ_API_KEY
    ollama           -- fully local/offline: `ollama pull llama3.2` then LLM_BACKEND=ollama
All are called through the standard `openai` client; only base_url changes.
"""
from __future__ import annotations

import argparse
import functools
import os
import sys
import textwrap

from dotenv import load_dotenv

load_dotenv()                       # read .env from the project folder (if present)

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

DB_DIR = os.environ.get("CHROMA_DIR", "chroma_db")
COLLECTION = "docchat"
EMBED_MODEL = os.environ.get("EMBED_MODEL", "all-MiniLM-L6-v2")

BACKENDS = {
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
               "model": os.environ.get("LLM_MODEL", "gemini-2.5-flash"),
               "key_env": "GEMINI_API_KEY"},
    "groq":   {"base_url": "https://api.groq.com/openai/v1",
               "model": os.environ.get("LLM_MODEL", "llama-3.3-70b-versatile"),
               "key_env": "GROQ_API_KEY"},
    "ollama": {"base_url": os.environ.get("OLLAMA_URL", "http://localhost:11434/v1"),
               "model": os.environ.get("LLM_MODEL", "llama3.2"),
               "key_env": None},
}

SYSTEM_PROMPT = """You are DocChat, a document question-answering assistant.

Rules, in order of importance:
1. Answer ONLY from the numbered context passages given to you.
2. If the answer is not in the context, reply exactly:
   "I don't know from these documents."
   Never use outside knowledge, never guess.
3. Cite the passage number in square brackets after every claim, like [1] or [2][3].
4. Be concise and concrete. Quote figures, dates and clause numbers exactly as written.
5. If the passages disagree, say so and cite both."""

USER_TEMPLATE = """Context passages:
{context}

Question: {question}

Answer (with [n] citations):"""


# --------------------------------------------------------------------------- keys
def get_key(name: str) -> str | None:
    """Environment variable first, then Colab secrets, then Streamlit secrets. None if absent."""
    if not name:
        return None
    val = os.environ.get(name)
    if val:
        return val
    try:
        from google.colab import userdata          # noqa: PLC0415 - optional dependency
        val = userdata.get(name)
        if val:
            return val
    except Exception:
        pass
    try:
        import streamlit as st                     # noqa: PLC0415 - optional dependency
        return st.secrets.get(name)                # type: ignore[no-any-return]
    except Exception:
        return None


# --------------------------------------------------------------------------- retrieval
@functools.lru_cache(maxsize=1)
def _embedder() -> SentenceTransformer:
    return SentenceTransformer(EMBED_MODEL)


@functools.lru_cache(maxsize=1)
def _collection():
    client = chromadb.PersistentClient(path=DB_DIR, settings=Settings(anonymized_telemetry=False))
    try:
        return client.get_collection(COLLECTION)
    except Exception:
        sys.exit(f"No collection '{COLLECTION}' in ./{DB_DIR}/. Run:  python ingest.py docs/")


def retrieve(question: str, k: int = 4, source: str | None = None) -> list[dict]:
    """Top-k chunks for a question. `source` restricts the search to one file."""
    qv = _embedder().encode([question], normalize_embeddings=True)[0].tolist()
    kwargs = {"query_embeddings": [qv], "n_results": k}
    if source:
        kwargs["where"] = {"source": source}       # metadata pre-filter
    res = _collection().query(**kwargs)
    hits = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        hits.append({
            "text": doc,
            "source": meta.get("source", "?"),
            "page": meta.get("page", "?"),
            "similarity": round(1.0 - float(dist), 3),   # Chroma gives distance, not similarity
        })
    return hits


def build_context(hits: list[dict]) -> str:
    return "\n\n".join(
        f"[{i}] ({h['source']}, page {h['page']})\n{h['text']}" for i, h in enumerate(hits, 1)
    )


# --------------------------------------------------------------------------- generation
def llm_client(backend: str | None = None):
    """Returns (client, model_name) or (None, reason) when no backend is usable."""
    from openai import OpenAI                      # imported here so retrieve-only needs no openai

    backend = (backend or os.environ.get("LLM_BACKEND", "gemini")).lower()
    cfg = BACKENDS.get(backend)
    if cfg is None:
        return None, f"Unknown LLM_BACKEND '{backend}'. Use one of: {', '.join(BACKENDS)}"
    key = get_key(cfg["key_env"]) if cfg["key_env"] else "ollama"   # Ollama ignores the key
    if not key:
        hint = {
            "gemini": "Get one at https://aistudio.google.com/apikey and put GEMINI_API_KEY=... in .env",
            "groq": "Get a free key at https://console.groq.com/keys and put GROQ_API_KEY=... in .env",
        }.get(backend, "Set it in .env or your environment.")
        return None, (f"No {cfg['key_env']} found. {hint} "
                      f"Or set LLM_BACKEND=ollama to run locally.")
    return OpenAI(api_key=key, base_url=cfg["base_url"]), cfg["model"]


def answer(question: str, k: int = 4, source: str | None = None,
           temperature: float = 0.0, backend: str | None = None) -> dict:
    """Full RAG turn. Always returns the hits, even when the LLM is unavailable."""
    hits = retrieve(question, k=k, source=source)
    if not hits:
        return {"answer": "No documents indexed yet. Run ingest.py first.", "hits": [], "model": None}

    client, model_or_reason = llm_client(backend)
    if client is None:
        return {"answer": f"[LLM skipped] {model_or_reason}\n\n"
                          f"Retrieved passages are shown below — retrieval works without any key.",
                "hits": hits, "model": None}

    resp = client.chat.completions.create(
        model=model_or_reason,
        temperature=temperature,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.format(
                context=build_context(hits), question=question)},
        ],
    )
    return {"answer": resp.choices[0].message.content.strip(), "hits": hits, "model": model_or_reason}


# --------------------------------------------------------------------------- CLI
def main() -> None:
    ap = argparse.ArgumentParser(description="Ask a question against the ingested documents.")
    ap.add_argument("question", help="the question to ask")
    ap.add_argument("-k", type=int, default=4, help="number of chunks to retrieve (default 4)")
    ap.add_argument("--source", default=None, help="restrict search to one filename")
    ap.add_argument("--retrieve-only", action="store_true", help="show chunks, do not call the LLM")
    ap.add_argument("--backend", default=None, choices=list(BACKENDS),
                    help="gemini (default), groq or ollama")
    args = ap.parse_args()

    if args.retrieve_only:
        for i, h in enumerate(retrieve(args.question, args.k, args.source), 1):
            print(f"\n[{i}] sim={h['similarity']}  {h['source']} p{h['page']}")
            print(textwrap.fill(h["text"][:400], 100))
        return

    out = answer(args.question, k=args.k, source=args.source, backend=args.backend)
    print("\n" + textwrap.fill(out["answer"], 100))
    print("\nSources:")
    for i, h in enumerate(out["hits"], 1):
        print(f"  [{i}] {h['source']} page {h['page']}  (similarity {h['similarity']})")
    if out["model"]:
        print(f"\nmodel: {out['model']}")


if __name__ == "__main__":
    main()
