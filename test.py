import os
import json
import faiss
import numpy as np
from tqdm import tqdm
from pathlib import Path
from typing import List, Dict, Tuple
from sentence_transformers import SentenceTransformer

# --- Local Model Configuration ---
SBERT_MODEL = "all-mpnet-base-v2"
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")

# --- Project Paths & Settings ---
INDEX_DIR = Path("indexes")
CHUNKS_PATH = Path("whatsapp_chunks.json")
TOP_K = 1

# --- Embedding Model Initialization ---
sbert = SentenceTransformer(SBERT_MODEL)

def embed_texts(texts: List[str]) -> np.ndarray:
    embs = sbert.encode(texts, show_progress_bar=False, normalize_embeddings=True)
    return np.array(embs, dtype=np.float32)

def build_indexes(chunks_json_path: Path, rebuild: bool = False):
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    with open(chunks_json_path, "r", encoding="utf-8") as f:
        user_chunks = json.load(f)

    for user, chunks in tqdm(user_chunks.items(), desc="Users"):
        safe_user = user.replace("/", "_").replace(" ", "_")
        idx_file = INDEX_DIR / f"{safe_user}.faiss"
        meta_file = INDEX_DIR / f"{safe_user}_meta.json"

        if idx_file.exists() and meta_file.exists() and not rebuild:
            continue

        if len(chunks) == 0:
            continue

        embeddings = embed_texts(chunks)
        dim = embeddings.shape[1]

        index = faiss.IndexFlatIP(dim)
        if embeddings.dtype != np.float32:
            embeddings = embeddings.astype(np.float32)
        index.add(embeddings)

        faiss.write_index(index, str(idx_file))

        meta = {
            "user": user,
            "chunks": chunks,
            "dim": dim,
            "n_chunks": len(chunks),
            "sbert_model": SBERT_MODEL
        }
        with open(meta_file, "w", encoding="utf-8") as mf:
            json.dump(meta, mf, ensure_ascii=False, indent=2)

def load_index_for_user(user: str) -> Tuple[faiss.Index, Dict]:
    safe_user = user.replace("/", "_").replace(" ", "_")
    idx_file = INDEX_DIR / f"{safe_user}.faiss"
    meta_file = INDEX_DIR / f"{safe_user}_meta.json"
    if not idx_file.exists() or not meta_file.exists():
        raise FileNotFoundError(f"No index found for user '{user}' at {idx_file}")

    index = faiss.read_index(str(idx_file))
    with open(meta_file, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return index, meta

def retrieve_user_chunks(user: str, query: str, top_k: int = TOP_K) -> List[Tuple[str, float]]:
    index, meta = load_index_for_user(user)
    chunks = meta["chunks"]
    q_emb = embed_texts([query]).astype(np.float32)
    D, I = index.search(q_emb, top_k)
    results = []
    for score, idx in zip(D[0], I[0]):
        if idx == -1 or idx >= len(chunks):
            continue
        results.append((chunks[idx], float(score)))
    return results

PROMPT_TEMPLATE = """You are a raw text impersonator. Your task is to generate a reply that perfectly mimics the linguistic style of '{user}'.

**CRITICAL RULES:**
1.  **NO AI PERSONALITY:** You must completely drop any AI or helpful assistant persona. Do not be polite. Do not add explanations. Your response should be raw.
2.  **EXACT STYLE MATCH:** Analyze the examples for grammar, slang, capitalization, punctuation, and sentence fragments. Your reply MUST copy this style exactly. Understand the  nature of the person from his exmaples, understand what his personality must be and keep your reply like that. For example if his examples show selfishness thatn the reply must be selfish as well.
3.  **STRICT LENGTH:** The reply MUST be very short, around 5-10 words. Do not exceed this.
4.  **EMOJI USAGE:** NO emojis.

--- EXAMPLES FROM {user} ---
{examples}
--- END EXAMPLES ---

Incoming message: "{incoming}"

Reply as {user}:
"""

def call_ollama_generate(prompt: str, max_tokens: int = 128) -> str:
    import requests
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "num_predict": max_tokens,
            "temperature": 0.7
        }
    }
    resp = requests.post(OLLAMA_URL, json=payload, timeout=60)
    resp.raise_for_status()
    j = resp.json()
    return j.get("response", "").strip()

def generate_reply(user: str, incoming_message: str, k: int = TOP_K) -> str:
    retrieved = retrieve_user_chunks(user, incoming_message, top_k=k)
    if len(retrieved) == 0:
        examples_text = "(no examples found for this user)"
    else:
        examples_text = "\n\n".join([f"- {c[0]} (score={c[1]:.3f})" for c in retrieved])

    prompt = PROMPT_TEMPLATE.format(user=user, examples=examples_text, incoming=incoming_message)
    return call_ollama_generate(prompt)

def interactive_loop():
    print("Loading pipeline. If needed, run build_indexes() first.")
    while True:
        user = input("\nEnter user tag (or 'list' to see available): ").strip()
        if user.lower() == "exit":
            break
        if user.lower() == "list":
            users = [p.stem.replace("_", " ") for p in INDEX_DIR.glob("*_meta.json")]
            print("Users (metadata files):", users)
            continue
        msg = input("Incoming message: ").strip()
        if not msg:
            continue
        try:
            reply = generate_reply(user, msg)
            print("\n--- Generated reply ---")
            print(reply)
        except Exception as e:
            print("Error:", e)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true", help="Build per-user FAISS indexes from whatsapp_chunks.json")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild even if indexes exist")
    parser.add_argument("--interactive", action="store_true", help="Run an interactive prompt to generate replies")
    args = parser.parse_args()

    if args.build:
        print("Building indexes from", CHUNKS_PATH)
        build_indexes(CHUNKS_PATH, rebuild=args.rebuild)
        print("Done building indexes.")
    if args.interactive:
        interactive_loop()

    if not (args.build or args.interactive):
        print("No action specified. Use --build and/or --interactive. Example:")
        print("  python test.py --build")
        print("  python test.py --interactive")