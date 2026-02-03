from typing import Protocol, Dict, Any


class LLMClient(Protocol):
    def generate_text(self, prompt: str) -> str: ...

    def generate_json(self, prompt: str) -> Dict[str, Any]: ...
