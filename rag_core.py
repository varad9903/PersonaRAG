import requests
from typing import List, Tuple
from openai import OpenAI

from config import OLLAMA_URL, OLLAMA_MODEL, PROMPT_TEMPLATE, TOP_K, OPENAI_API_KEY, OPENAI_MODEL
from vector_store import load_index_for_user, embed_texts

openai_client = None
if OPENAI_API_KEY and "your-sk-api-key-here" not in OPENAI_API_KEY:
    openai_client = OpenAI(api_key=OPENAI_API_KEY)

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

def generate_llm_reply(prompt: str, llm_provider: str) -> str:
    if llm_provider == "openai":
        if not openai_client:
            raise ValueError("OpenAI API key not found or is invalid. Please add your key to the config.py file.")
        
        response = openai_client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=30
        )
        return response.choices[0].message.content.strip()

    elif llm_provider == "ollama":
        payload = {
            "model": OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {"num_predict": 128, "temperature": 0.7}
        }
        resp = requests.post(OLLAMA_URL, json=payload, timeout=60)
        resp.raise_for_status()
        return resp.json().get("response", "").strip()
    
    else:
        raise ValueError(f"Unsupported LLM provider: {llm_provider}")

def generate_reply(user: str, incoming_message: str, llm_provider: str) -> str:
    retrieved = retrieve_user_chunks(user, incoming_message)
    if not retrieved:
        examples_text = "(no examples found for this user)"
    else:
        examples_text = "\n\n".join([f"- {c[0]} (score={c[1]:.3f})" for c in retrieved])

    prompt = PROMPT_TEMPLATE.format(user=user, examples=examples_text, incoming=incoming_message)
    return generate_llm_reply(prompt, llm_provider)