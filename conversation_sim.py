import json
import random
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from config import (
    INDEX_DIR,
    CHUNKS_PATH,
    SIM_MAX_TURNS,
    SIM_OUTPUT_DIR,
)
from agent import PersonaAgent, ConversationTurn


def load_available_personas(llm_provider: str) -> List[PersonaAgent]:
    chunk_counts = {}
    if CHUNKS_PATH.exists():
        with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
            raw = json.load(f)
        chunk_counts = {user: len(chunks) for user, chunks in raw.items()}

    agents = []
    for idx_file in sorted(INDEX_DIR.glob("*.faiss")):
        safe_name = idx_file.stem
        meta_file = INDEX_DIR / f"{safe_name}_meta.json"

        if meta_file.exists():
            with open(meta_file, "r", encoding="utf-8") as f:
                meta = json.load(f)
            persona_name = meta.get("user", safe_name.replace("_", " "))
        else:
            persona_name = safe_name.replace("_", " ")

        count = chunk_counts.get(persona_name, 1)
        agents.append(
            PersonaAgent(
                name=persona_name,
                llm_provider=llm_provider,
                message_count=max(count, 1),
            )
        )
    return agents


def select_agents_interactively(available: List[PersonaAgent]) -> List[PersonaAgent]:
    print("\nAvailable Personas:")
    for i, agent in enumerate(available, start=1):
        print(f"  [{i}] {agent.name} ({agent.message_count} messages)")

    while True:
        raw = input("\nEnter persona numbers to include (e.g. 1,3,4) or 'all': ").strip()
        if raw.lower() == "all":
            return list(available)
        try:
            indices = [int(x.strip()) - 1 for x in raw.split(",")]
            selected = [available[i] for i in indices]
            if len(selected) < 2:
                print("Please select at least 2 personas for a conversation.")
                continue
            return selected
        except (ValueError, IndexError):
            print("Invalid selection. Please try again.")


def pick_starting_agent(agents: List[PersonaAgent]) -> PersonaAgent:
    print("\nWho starts the conversation?")
    for i, a in enumerate(agents, start=1):
        print(f"  [{i}] {a.name}")

    while True:
        raw = input("Enter number: ").strip()
        try:
            idx = int(raw) - 1
            if 0 <= idx < len(agents):
                return agents[idx]
        except ValueError:
            pass
        print("Invalid choice, enter a valid number.")


def pick_turn_mode() -> str:
    print("\nTurn order mode:")
    print("  [1] Sequential (round-robin)")
    print("  [2] Probabilistic (weighted by message frequency)")
    while True:
        choice = input("Select mode (1 or 2): ").strip()
        if choice == "1":
            return "sequential"
        if choice == "2":
            return "probabilistic"
        print("Invalid choice. Enter 1 or 2.")


def next_agent_sequential(
    agents: List[PersonaAgent], turn_index: int, last_speaker: Optional[PersonaAgent]
) -> PersonaAgent:
    n = len(agents)
    candidate = agents[turn_index % n]
    if candidate is last_speaker and n > 1:
        candidate = agents[(turn_index + 1) % n]
    return candidate


def next_agent_probabilistic(
    agents: List[PersonaAgent], last_speaker: Optional[PersonaAgent]
) -> PersonaAgent:
    pool = [a for a in agents if a is not last_speaker] if len(agents) > 1 else agents
    weights = [a.message_count for a in pool]
    return random.choices(pool, weights=weights, k=1)[0]


def save_transcript(
    agents: List[PersonaAgent], topic: str, mode: str, log: List[ConversationTurn]
) -> Path:
    SIM_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = SIM_OUTPUT_DIR / f"sim_{timestamp}.txt"

    participants = ", ".join(a.name for a in agents)
    header = (
        f"PersonaRAG Simulation Transcript\n"
        f"{'-' * 40}\n"
        f"Participants : {participants}\n"
        f"Topic        : {topic}\n"
        f"Mode         : {mode}\n"
        f"Timestamp    : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"{'-' * 40}\n\n"
    )

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(header)
        for turn in log:
            f.write(str(turn) + "\n")

    return out_path


def run_simulation(llm_provider: str = "ollama"):
    print("\n--- PersonaRAG Multi-Agent Simulator ---")

    available = load_available_personas(llm_provider)
    if not available:
        print("No persona indexes found. Run 'python main.py --build' first.")
        return

    agents = select_agents_interactively(available)
    print(f"Selected: {', '.join(a.name for a in agents)}")

    topic = input("\nEnter conversation topic / opening message: ").strip()
    if not topic:
        topic = "Hey, what's up?"

    starter = pick_starting_agent(agents)
    mode = pick_turn_mode()

    raw_turns = input(f"\nMax turns (default {SIM_MAX_TURNS}): ").strip()
    try:
        max_turns = int(raw_turns) if raw_turns else SIM_MAX_TURNS
    except ValueError:
        max_turns = SIM_MAX_TURNS

    print("\n--- Simulation Started ---\n")
    conversation_log = [ConversationTurn(speaker="Topic", message=topic)]
    print(str(conversation_log[0]))

    # First turn
    print(f"\n[Turn 1] {starter.name}...")
    try:
        reply = starter.respond(conversation_log)
    except Exception as e:
        reply = f"(generation error: {e})"

    turn = ConversationTurn(speaker=starter.name, message=reply)
    conversation_log.append(turn)
    print(str(turn))
    last_speaker = starter

    # Simulation loop
    for turn_idx in range(1, max_turns):
        if mode == "sequential":
            current_agent = next_agent_sequential(agents, turn_idx, last_speaker)
        else:
            current_agent = next_agent_probabilistic(agents, last_speaker)

        print(f"\n[Turn {turn_idx + 1}] {current_agent.name}...")
        try:
            reply = current_agent.respond(conversation_log)
        except Exception as e:
            reply = f"(generation error: {e})"

        turn = ConversationTurn(speaker=current_agent.name, message=reply)
        conversation_log.append(turn)
        print(str(turn))
        last_speaker = current_agent

        if (turn_idx + 1) % 5 == 0 and turn_idx + 1 < max_turns:
            cont = input("\nContinue? [Y/n]: ").strip().lower()
            if cont == "n":
                break

    print("\n--- Simulation Ended ---")
    save = input("Save transcript to file? [Y/n]: ").strip().lower()
    if save != "n":
        out_file = save_transcript(agents, topic, mode, conversation_log)
        print(f"Transcript saved to: {out_file}")
