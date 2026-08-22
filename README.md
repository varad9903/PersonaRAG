# PersonaRAG

A RAG pipeline and multi-agent chat simulator built on WhatsApp chat exports. It creates per-user vector indexes from message histories so an LLM can mimic each person's conversational style (slang, brevity, phrasing). It also includes a multi-agent simulation mode where multiple persona agents converse with each other in a virtual group chat.

## Requirements

Install the required Python packages:

```bash
pip install faiss-cpu sentence-transformers tqdm requests openai
```

If you plan to use local fine-tuned LoRA models on GPU:
```bash
pip install torch transformers peft bitsandbytes
```

For the local LLM backend, install [Ollama](https://ollama.com/) and pull a model:
```bash
ollama pull llama3.2
```

## How to Run

### 1. Process WhatsApp Export
Export a WhatsApp chat (without media) as a `.txt` file and place it in the project root (default configured as `WhatsApp Chat with Go goa gone.txt`). Then generate chunks:

```bash
python main.py --process
```

This parses messages and groups consecutive texts by user into `whatsapp_chunks.json`.

### 2. Build FAISS Indexes
Create vector embeddings for all users using `all-mpnet-base-v2`:

```bash
python main.py --build
```

The resulting index files and chunk metadata are saved in `indexes/`.

### 3. Interactive Persona Chat
Chat with a specific friend's persona directly:

```bash
python main.py --interactive --llm ollama
```

### 4. Multi-Agent Conversation Simulation
Simulate a group discussion among selected personas on a given topic:

```bash
python main.py --simulate --llm ollama
```

The simulator allows you to:
- Select which friends (personas) participate
- Set a topic / opening seed prompt
- Pick the starting speaker
- Choose turn progression: sequential (round-robin) or probabilistic (weighted by original message activity)
- Save transcripts to `simulated_chats/`

## Configuration

Edit `config.py` to change:
- Chat input file path (`INPUT_FILE`)
- LLM backend and model (`OLLAMA_MODEL`, `OPENAI_API_KEY`, etc.)
- Top-K retrieval count (`TOP_K`)
- Simulation memory window and max turns (`SIM_MEMORY_WINDOW`, `SIM_MAX_TURNS`)

## Project Structure

- `data_processor.py`: Parses raw WhatsApp chat text and groups messages into chunks.
- `vector_store.py`: Builds and queries FAISS indexes with SentenceTransformers.
- `rag_core.py`: Retrieves style examples and constructs prompts for Ollama/OpenAI/LoRA backends.
- `agent.py`: `PersonaAgent` definition maintaining conversation memory.
- `conversation_sim.py`: Multi-agent orchestration loop and turn management.
- `chat_finetune.py`: Optional LoRA adapter loading and inference for fine-tuned local models.
- `main.py`: CLI entry point.