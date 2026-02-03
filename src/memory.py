import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Dict, Any, Optional

from .schemas import SessionSummaryOutput
from .utils import estimate_message_tokens, now_iso


@dataclass
class Message:
    role: str
    content: str
    timestamp: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> "Message":
        return Message(
            role=data.get("role", "user"),
            content=data.get("content", ""),
            timestamp=data.get("timestamp", now_iso()),
        )


@dataclass
class SessionState:
    session_id: str
    messages: List[Message]
    summary: Optional[Dict[str, Any]]
    summary_history: List[Dict[str, Any]]
    message_offset: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_id": self.session_id,
            "messages": [msg.to_dict() for msg in self.messages],
            "summary": self.summary,
            "summary_history": self.summary_history,
            "message_offset": self.message_offset,
        }

    @staticmethod
    def empty(session_id: str) -> "SessionState":
        return SessionState(
            session_id=session_id,
            messages=[],
            summary=None,
            summary_history=[],
            message_offset=0,
        )


class FileSessionStore:
    def __init__(self, base_dir: str):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, session_id: str) -> Path:
        return self.base_dir / f"{session_id}.json"

    def load(self, session_id: str) -> SessionState:
        path = self._path(session_id)
        if not path.exists():
            return SessionState.empty(session_id)
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        messages = [Message.from_dict(row) for row in payload.get("messages", [])]
        return SessionState(
            session_id=payload.get("session_id", session_id),
            messages=messages,
            summary=payload.get("summary"),
            summary_history=payload.get("summary_history", []),
            message_offset=payload.get("message_offset", 0),
        )

    def save(self, state: SessionState) -> None:
        path = self._path(state.session_id)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(state.to_dict(), handle, ensure_ascii=True, indent=2)

    def reset(self, session_id: str) -> None:
        self.save(SessionState.empty(session_id))


class SessionMemory:
    def __init__(self, session_id: str, store_dir: str):
        self.store = FileSessionStore(store_dir)
        self.state = self.store.load(session_id)

    def add_message(self, role: str, content: str, timestamp: Optional[str] = None) -> None:
        self.state.messages.append(
            Message(role=role, content=content, timestamp=timestamp or now_iso())
        )

    def get_recent_messages(self, n: int) -> List[Dict[str, Any]]:
        return [msg.to_dict() for msg in self.state.messages[-n:]]

    def context_size(self, token_method: str = "word") -> int:
        return sum(
            estimate_message_tokens(msg.role, msg.content, method=token_method)
            for msg in self.state.messages
        )

    def maybe_summarize(
        self,
        max_context_tokens: int,
        token_method: str,
        summarizer,
        summary_target_ratio: float = 0.6,
    ) -> Optional[SessionSummaryOutput]:
        current_size = self.context_size(token_method=token_method)
        if current_size <= max_context_tokens:
            return None

        target_tokens = int(max_context_tokens * summary_target_ratio)
        running = 0
        keep_index = len(self.state.messages)
        for idx in range(len(self.state.messages) - 1, -1, -1):
            message = self.state.messages[idx]
            running += estimate_message_tokens(
                message.role, message.content, method=token_method
            )
            if running >= target_tokens:
                keep_index = idx
                break

        if keep_index <= 0:
            return None

        to_summarize = self.state.messages[:keep_index]
        from_idx = self.state.message_offset
        to_idx = self.state.message_offset + keep_index - 1
        summary_output = summarizer.summarize(
            [msg.to_dict() for msg in to_summarize], from_idx=from_idx, to_idx=to_idx
        )

        self.state.summary = summary_output.to_dict()
        self.state.summary_history.append(summary_output.to_dict())
        self.state.messages = self.state.messages[keep_index:]
        self.state.message_offset += keep_index
        return summary_output

    def latest_summary(self) -> Optional[Dict[str, Any]]:
        return self.state.summary

    def save(self) -> None:
        self.store.save(self.state)

    def reset(self) -> None:
        self.state = SessionState.empty(self.state.session_id)
        self.store.reset(self.state.session_id)
