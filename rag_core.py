# rag_core.py
import requests
from typing import List, Tuple
from config import OLLAMA_URL, OLLAMA_MODEL, PROMPT_TEMPLATE, TOP_K
from vector_store import load_index_for_user, embed_texts

def retrieve_user_chunks(user: str, query: str) -> List[Tuple[str, float]]:
    index, meta = load_index_for_user(user)
    chunks = meta["chunks"]
    q_emb = embed_texts([query])
    distances, indices = index.search(q_emb, TOP_K)
    
    results = []
    for score, idx in zip(distances[0], indices[0]):
        if idx != -1:
            results.append((chunks[idx], float(score)))
    return results

def call_ollama_generate(prompt: str) -> str:
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"num_predict": 128, "temperature": 0.7}
    }
    resp = requests.post(OLLAMA_URL, json=payload, timeout=60)
    resp.raise_for_status()
    return resp.json().get("response", "").strip()

def generate_reply(user: str, incoming_message: str) -> str:
    retrieved = retrieve_user_chunks(user, incoming_message)
    if not retrieved:
        examples_text = "(no examples found for this user)"
    else:
        examples_text = "\n\n".join([f"- {c[0]} (score={c[1]:.3f})" for c in retrieved])

    prompt = PROMPT_TEMPLATE.format(user=user, examples=examples_text, incoming=incoming_message)
    return call_ollama_generate(prompt)