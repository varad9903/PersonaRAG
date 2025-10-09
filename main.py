import argparse
from config import INPUT_FILE, OUTPUT_FILE, CHUNKS_PATH, INDEX_DIR
from data_processor import process_chat_file
from vector_store import build_indexes
from rag_core import generate_reply

def interactive_loop(llm_provider: str):
    print(f"Starting interactive session with provider: {llm_provider.upper()}...")
    while True:
        user = input("\nEnter user tag (or 'list' to see available): ").strip()
        if user.lower() == "exit":
            break
        if user.lower() == "list":
            users = [p.stem.replace("_meta", "").replace("_", " ") for p in INDEX_DIR.glob("*.faiss")]
            print("Available users:", users)
            continue
        
        msg = input("Incoming message: ").strip()
        if not msg:
            continue
        
        try:
            reply = generate_reply(user, msg, llm_provider)
            print("\n--- Generated reply ---")
            print(reply)
        except Exception as e:
            print(f"An error occurred: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PersonaRAG: A chat impersonation tool.")
    parser.add_argument("--llm", type=str, default="ollama", choices=["ollama", "openai"], help="Specify the LLM provider to use.")
    parser.add_argument("--process", action="store_true", help="Process the raw chat file into chunks.")
    parser.add_argument("--build", action="store_true", help="Build FAISS indexes from the chunks file.")
    parser.add_argument("--interactive", action="store_true", help="Run the interactive chat session.")
    parser.add_argument("--rebuild", action="store_true", help="Force rebuild of existing indexes.")
    args = parser.parse_args()

    if args.process:
        process_chat_file(INPUT_FILE, OUTPUT_FILE)
    
    if args.build:
        build_indexes(CHUNKS_PATH, rebuild=args.rebuild)
        
    if args.interactive:
        interactive_loop(llm_provider=args.llm)

    if not any([args.process, args.build, args.interactive]):
        parser.print_help()