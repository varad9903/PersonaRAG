from dataclasses import dataclass
from typing import List
from config import SIM_MEMORY_WINDOW
from rag_core import generate_reply_from_context


@dataclass
class ConversationTurn:
    speaker: str
    message: str

    def __str__(self) -> str:
        return f"[{self.speaker}]: {self.message}"


class PersonaAgent:
    def __init__(
        self,
        name: str,
        llm_provider: str = "ollama",
        memory_window: int = SIM_MEMORY_WINDOW,
        message_count: int = 1,
    ):
        self.name = name
        self.llm_provider = llm_provider
        self.memory_window = memory_window
        self.message_count = message_count

    def respond(self, conversation_log: List[ConversationTurn]) -> str:
        # Keep only the last N turns for context
        recent = conversation_log[-self.memory_window:]
        context_str = "\n".join(str(turn) for turn in recent)
        return generate_reply_from_context(
            user=self.name,
            context=context_str,
            llm_provider=self.llm_provider,
        )

    def __repr__(self) -> str:
        return f"PersonaAgent(name='{self.name}', provider='{self.llm_provider}')"
