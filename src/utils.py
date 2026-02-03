import json
import re
from datetime import datetime, timezone
from typing import Iterable, Dict, Any, List


WORD_RE = re.compile(r"[A-Za-z0-9']+")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def estimate_tokens(text: str, method: str = "word") -> int:
    if not text:
        return 0
    if method == "char":
        return max(1, len(text) // 4)
    if method == "word":
        return len(WORD_RE.findall(text))
    return len(text.split())


def estimate_message_tokens(role: str, content: str, method: str = "word") -> int:
    return estimate_tokens(f"{role}: {content}", method=method)


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as handle:
        content = handle.read()

    stripped = content.strip()
    if not stripped:
        return []

    if stripped.startswith("["):
        data = json.loads(stripped)
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            return [data]
        raise ValueError("JSON array file must contain objects.")

    rows: List[Dict[str, Any]] = []
    for line in stripped.splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def write_json(path: str, payload: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=True, indent=2)


def format_messages(messages: Iterable[Dict[str, Any]]) -> str:
    lines: List[str] = []
    for message in messages:
        role = message.get("role", "user").capitalize()
        content = message.get("content", "")
        lines.append(f"{role}: {content}")
    return "\n".join(lines)
