from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

from config import TOP_K
from vector_store import load_index_for_user, embed_texts

BASE_MODEL_ID = "NousResearch/Nous-Hermes-2-Mistral-7B-DPO"
ADAPTERS_DIR = "trained_adapters"

current_model = None
current_tokenizer = None
current_persona = None


def load_persona_model(persona_name: str):
    global current_model, current_tokenizer, current_persona

    if persona_name == current_persona and current_model is not None:
        return

    print(f"Loading model for persona: {persona_name}")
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


def retrieve_chunks(user: str, query: str):
    index, meta = load_index_for_user(user)
    chunks = meta["chunks"]
    q_emb = embed_texts([query])
    distances, indices = index.search(q_emb, TOP_K)

    results = []
    for score, idx in zip(distances[0], indices[0]):
        if idx != -1:
            results.append((chunks[idx], float(score)))
    return results


def generate_reply(persona: str, incoming_message: str) -> str:
    rag_context = retrieve_chunks(persona, incoming_message)
    examples_text = "\n".join(f"- {c[0]}" for c in rag_context) if rag_context else "(no examples found)"

    prompt_content = f"""Impersonate {persona}. Match their grammar, slang, capitalization, and punctuation from the examples below.
Keep the reply short.

Examples from {persona}:
{examples_text}

Message: "{incoming_message}"
"""

    chat_prompt = [
        {"role": "system", "content": "You are a raw text impersonator."},
        {"role": "user", "content": prompt_content},
    ]

    final_prompt = current_tokenizer.apply_chat_template(chat_prompt, tokenize=False, add_generation_prompt=True)
    inputs = current_tokenizer(final_prompt, return_tensors="pt").to("cuda")

    outputs = current_model.generate(
        **inputs,
        max_new_tokens=30,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
    )

    response = current_tokenizer.decode(outputs[0], skip_special_tokens=True)
    return response.split("<|im_start|>assistant\n")[-1].replace("<|im_end|>", "").strip()


def interactive_loop():
    while True:
        persona = input("\nEnter persona name (or 'list', 'exit'): ").strip()
        if persona.lower() == "exit":
            break
        if persona.lower() == "list":
            adapters = [d.name.replace("-adapter", "").replace("_", " ") for d in Path(ADAPTERS_DIR).iterdir() if d.is_dir()]
            print("Available personas:", adapters)
            continue

        try:
            load_persona_model(persona)
            print(f"Chatting with {persona}. Type 'exit' to switch.")

            while True:
                msg = input("You: ").strip()
                if msg.lower() == "exit":
                    break
                reply = generate_reply(persona, msg)
                print(f"{persona}: {reply}")

        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    interactive_loop()