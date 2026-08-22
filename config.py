from pathlib import Path

# Paths
INPUT_FILE = "WhatsApp Chat with Go goa gone.txt"
OUTPUT_FILE = "whatsapp_chunks.json"
INDEX_DIR = Path("indexes")
CHUNKS_PATH = Path("whatsapp_chunks.json")

# Model settings
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.2"

OPENAI_API_KEY = "KEY"
OPENAI_MODEL = "gpt-3.5-turbo"

BASE_MODEL_ID = "NousResearch/Nous-Hermes-2-Mistral-7B-DPO"
ADAPTERS_DIR = "trained_adapters"
SBERT_MODEL = "all-mpnet-base-v2"

# RAG & simulator settings
MAX_CHUNK_SIZE = 999
TOP_K = 3
SIM_MAX_TURNS = 20
SIM_MEMORY_WINDOW = 6
SIM_OUTPUT_DIR = Path("simulated_chats")

# Prompts
PROMPT_TEMPLATE = """You are roleplaying as {user}. Mimic their texting style, slang, capitalization, and punctuation based on the examples below.
Keep your response short (5-15 words) and natural. Do not act like an AI assistant.

Examples from {user}:
{examples}

Message: "{incoming}"
Reply as {user}:
"""

SIM_CONV_PROMPT = """You are roleplaying as {user} in a group chat. Mimic their texting style, slang, and punctuation based on their past messages.
Keep your reply short (5-15 words) and directly respond to the ongoing conversation. Do not prepend your name.

Examples from {user}:
{examples}

Conversation so far:
{context}

Reply as {user}:
"""