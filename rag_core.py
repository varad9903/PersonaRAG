from pathlib import Path
from typing import List, Tuple
import requests
import torch
from openai import OpenAI
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

from config import (
    OLLAMA_URL, OLLAMA_MODEL, PROMPT_TEMPLATE, SIM_CONV_PROMPT, TOP_K,
    OPENAI_API_KEY, OPENAI_MODEL, BASE_MODEL_ID, ADAPTERS_DIR
)
from vector_store import load_index_for_user, embed_texts

# Cache local models in memory
current_model = None
current_tokenizer = None
current_persona = None

openai_client = None
if OPENAI_API_KEY and "KEY" not in OPENAI_API_KEY:
    openai_client = OpenAI(api_key=OPENAI_API_KEY)


def load_local_persona_model(persona_name: str):
    global current_model, current_tokenizer, current_persona

    if persona_name == current_persona and current_model is not None:
        return

    print(f"Loading local model for persona '{persona_name}'...")
    current_model = None
    current_tokenizer = None
    torch.cuda.empty_cache()

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto"
    )

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token

    safe_name = persona_name.replace("/", "_").replace(" ", "_")
    adapter_path = Path(ADAPTERS_DIR) / f"{safe_name}-adapter"

    if not adapter_path.exists():
        raise FileNotFoundError(f"Adapter not found: {adapter_path}")

    model = PeftModel.from_pretrained(base_model, str(adapter_path))

    current_model = model
    current_tokenizer = tokenizer
    current_persona = persona_name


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


def generate_llm_reply(prompt: str, llm_provider: str, persona: str) -> str:
    if llm_provider == "local":
        load_local_persona_model(persona)
        chat_prompt = [{"role": "user", "content": prompt}]
        final_prompt = current_tokenizer.apply_chat_template(chat_prompt, tokenize=False, add_generation_prompt=True)
        inputs = current_tokenizer(final_prompt, return_tensors="pt").to("cuda")

        outputs = current_model.generate(
            **inputs, max_new_tokens=30, do_sample=True, temperature=0.7, top_p=0.9
        )
        response = current_tokenizer.decode(outputs[0], skip_special_tokens=True)
        return response.split("<|im_start|>assistant\n")[-1].strip()

    elif llm_provider == "openai":
        if not openai_client:
            raise ValueError("OpenAI client not initialized. Check OPENAI_API_KEY.")
        response = openai_client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=30
        )
        return response.choices[0].message.content.strip()

    elif llm_provider == "ollama":
        payload = {"model": OLLAMA_MODEL, "prompt": prompt, "stream": False}
        resp = requests.post(OLLAMA_URL, json=payload, timeout=60)
        resp.raise_for_status()
        return resp.json().get("response", "").strip()

    raise ValueError(f"Unknown LLM provider: {llm_provider}")


def generate_reply(user: str, incoming_message: str, llm_provider: str) -> str:
    retrieved = retrieve_user_chunks(user, incoming_message)
    examples_text = "\n".join(f"- {c[0]}" for c in retrieved) if retrieved else "(no examples found)"
    prompt = PROMPT_TEMPLATE.format(user=user, examples=examples_text, incoming=incoming_message)
    return generate_llm_reply(prompt, llm_provider, persona=user)


def generate_reply_from_context(user: str, context: str, llm_provider: str) -> str:
    lines = [line.strip() for line in context.splitlines() if line.strip()]
    query = lines[-1] if lines else context

    retrieved = retrieve_user_chunks(user, query)
    examples_text = "\n".join(f"- {c[0]}" for c in retrieved) if retrieved else "(no examples found)"

    prompt = SIM_CONV_PROMPT.format(user=user, examples=examples_text, context=context)
    return generate_llm_reply(prompt, llm_provider, persona=user)