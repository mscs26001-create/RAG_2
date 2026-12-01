"""
Hybrid RAG with re-ranking:
  BM25 (sparse) + FAISS dense retrieval -> Reciprocal Rank Fusion -> cross-encoder re-rank -> LLM
Generation: Cohere Command (if COHERE_API_KEY is set), otherwise a local FLAN-T5 model.
"""
import argparse
import glob
import os
import re

import faiss
import numpy as np
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

load_dotenv()   # reads COHERE_API_KEY from a local .env file (never committed to git)

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
LOCAL_GEN_MODEL = "google/flan-t5-base"
COHERE_MODEL = os.getenv("COHERE_MODEL", "command-a-plus-05-2026")

DEMO_QUESTIONS = [
    "What does CALCULATE do in DAX?",
    "How can overfitting be reduced?",
    "What is the difference between drill-down and drill-through?",
]


def tokenize(text):
    return re.findall(r"\w+", text.lower())


# ------------------------------------------------------------ 1. load + chunk
def load_and_chunk(folder, size=100, overlap=25):
    chunks = []
    for path in sorted(glob.glob(os.path.join(folder, "*.txt"))):
        with open(path, encoding="utf-8") as f:
            words = f.read().split()
        step = size - overlap
        for i, s in enumerate(range(0, max(len(words) - overlap, 1), step)):
            chunks.append({"source": os.path.basename(path), "chunk_id": i,
                           "text": " ".join(words[s:s + size])})
    print(f"[load+chunk] {len(chunks)} chunks from '{folder}'")
    return chunks


# ------------------------------------------------------------ 2. indexes + retrieval
class HybridRetriever:
    def __init__(self, chunks):
        self.chunks = chunks
        texts = [c["text"] for c in chunks]
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])             # sparse index
        self.embedder = SentenceTransformer(EMBED_MODEL)                 # dense index
        vecs = self.embedder.encode(texts, normalize_embeddings=True,
                                    show_progress_bar=False).astype("float32")
        self.index = faiss.IndexFlatIP(vecs.shape[1])
        self.index.add(vecs)
        self.reranker = CrossEncoder(RERANK_MODEL)                       # re-ranker
        print(f"[index] BM25 + FAISS built over {len(chunks)} chunks")

    def sparse(self, q, n):
        scores = self.bm25.get_scores(tokenize(q))
        return [int(i) for i in np.argsort(scores)[::-1][:n]]

    def dense(self, q, n):
        v = self.embedder.encode([q], normalize_embeddings=True).astype("float32")
        _, ids = self.index.search(v, n)
        return [int(i) for i in ids[0]]

    @staticmethod
    def rrf(rank_lists, k=60):
        """Reciprocal Rank Fusion: score = sum 1/(k + rank)."""
        fused = {}
        for ranks in rank_lists:
            for r, doc_id in enumerate(ranks):
                fused[doc_id] = fused.get(doc_id, 0) + 1.0 / (k + r + 1)
        return sorted(fused, key=fused.get, reverse=True)

    def search(self, q, n_candidates=8, top_k=3, verbose=True):
        sp, de = self.sparse(q, n_candidates), self.dense(q, n_candidates)
        fused = self.rrf([sp, de])[:n_candidates]
        scores = self.reranker.predict([(q, self.chunks[i]["text"]) for i in fused])
        reranked = [fused[i] for i in np.argsort(scores)[::-1][:top_k]]
        if verbose:
            def show(name, ids):
                tags = [f"{self.chunks[i]['source'][:-4]}#{self.chunks[i]['chunk_id']}" for i in ids[:4]]
                print(f"   {name:<10}{tags}")
            print("[retrieve] ranking at each stage:")
            show("BM25", sp); show("Dense", de); show("RRF", fused); show("Reranked", reranked)
        return [self.chunks[i] for i in reranked]


# ------------------------------------------------------------ 3. generation
def build_prompt(q, hits):
    ctx = "\n\n".join(f"[{i+1}] ({h['source']}) {h['text']}" for i, h in enumerate(hits))
    return ("Answer the question using ONLY the context below, in 2-3 clear sentences. "
            "If the context does not contain the answer, say you don't know.\n\n"
            f"Context:\n{ctx}\n\nQuestion: {q}")


def generate_cohere(prompt):
    import cohere
    co = cohere.ClientV2(os.environ["COHERE_API_KEY"])
    resp = co.chat(model=COHERE_MODEL, messages=[{"role": "user", "content": prompt}])
    # Some Cohere models also return "thinking" items; keep only the text parts.
    return "".join(c.text for c in resp.message.content if getattr(c, "type", "") == "text").strip()


def generate_local(prompt):
    if not hasattr(generate_local, "model"):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        generate_local.tok = AutoTokenizer.from_pretrained(LOCAL_GEN_MODEL)
        generate_local.model = AutoModelForSeq2SeqLM.from_pretrained(LOCAL_GEN_MODEL)
    inputs = generate_local.tok(prompt, return_tensors="pt", truncation=True, max_length=1024)
    out = generate_local.model.generate(**inputs, max_new_tokens=150, num_beams=4)
    return generate_local.tok.decode(out[0], skip_special_tokens=True).strip()


def generate(prompt):
    if os.getenv("COHERE_API_KEY"):
        try:
            return generate_cohere(prompt)
        except Exception as e:                     # wrong model name, quota, network ...
            print(f"[warn] Cohere call failed ({type(e).__name__}: {e}). Falling back to local model.")
    return generate_local(prompt)


# ------------------------------------------------------------ CLI
def main():
    ap = argparse.ArgumentParser(description="Hybrid RAG demo")
    ap.add_argument("--data", default="data")
    ap.add_argument("--question", help="ask one question")
    ap.add_argument("--demo", action="store_true", help="run 3 built-in sample questions")
    ap.add_argument("--top_k", type=int, default=3)
    a = ap.parse_args()

    backend = f"Cohere ({COHERE_MODEL})" if os.getenv("COHERE_API_KEY") else f"local {LOCAL_GEN_MODEL}"
    print(f"[generator] {backend}")
    retriever = HybridRetriever(load_and_chunk(a.data))

    def ask(q):
        print("\n" + "=" * 70 + f"\nQUESTION: {q}")
        hits = retriever.search(q, top_k=a.top_k)
        print("SOURCES :", ", ".join(sorted({h["source"] for h in hits})))
        print("ANSWER  :", generate(build_prompt(q, hits)))

    if a.demo:
        for q in DEMO_QUESTIONS:
            ask(q)
    elif a.question:
        ask(a.question)
    else:
        print("\nAsk questions (type 'exit' to quit).")
        while True:
            q = input("\nQ> ").strip()
            if q.lower() in {"exit", "quit", ""}:
                break
            ask(q)


if __name__ == "__main__":
    main()
