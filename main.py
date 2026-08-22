import argparse
from config import INPUT_FILE, OUTPUT_FILE, CHUNKS_PATH, INDEX_DIR
from data_processor import process_chat_file
from vector_store import build_indexes
from rag_core import generate_reply
from conversation_sim import run_simulation


def interactive_loop(llm_provider: str):
    print(f"Starting interactive session with {llm_provider.upper()}...")
    while True:
        user = input("\nEnter persona name (or 'list', 'exit'): ").strip()
        if user.lower() == "exit":
            break
        if user.lower() == "list":
            try:
                users = [p.stem.replace("_meta", "").replace("_", " ") for p in INDEX_DIR.glob("*.faiss")]
                print("Available personas:", users)
            except FileNotFoundError:
                print("No index directory found. Run --build first.")
            continue

        msg = input("Message: ").strip()
        if not msg:
            continue

        try:
            reply = generate_reply(user, msg, llm_provider)
            print(f"\n[{user}]: {reply}")
        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PersonaRAG: Persona-conditioned RAG and conversation simulation.")
    parser.add_argument("--llm", type=str, default="ollama", choices=["ollama", "openai", "local"], help="LLM backend to use")
    parser.add_argument("--process", action="store_true", help="Parse WhatsApp export into message chunks")
    parser.add_argument("--build", action="store_true", help="Build FAISS vector indexes")
    parser.add_argument("--interactive", action="store_true", help="Run interactive single-persona chat")
    parser.add_argument("--simulate", action="store_true", help="Run multi-agent group chat simulation")
    parser.add_argument("--rebuild", action="store_true", help="Force rebuilding indexes")
    args = parser.parse_args()

    if args.process:
        process_chat_file(INPUT_FILE, OUTPUT_FILE)

    if args.build:
        build_indexes(CHUNKS_PATH, rebuild=args.rebuild)

    if args.interactive:
        interactive_loop(llm_provider=args.llm)

    if args.simulate:
        run_simulation(llm_provider=args.llm)

    if not any([args.process, args.build, args.interactive, args.simulate]):
        parser.print_help()