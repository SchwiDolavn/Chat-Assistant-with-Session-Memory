import json
import re
from typing import List, Dict, Any

from .llm_base import LLMClient
from .schemas import (
    SessionSummary,
    SessionSummaryOutput,
    MessageRange,
    SESSION_SUMMARY_SCHEMA,
    normalize_session_summary_output,
)
from .utils import estimate_message_tokens


PREF_RE = re.compile(r"\b(prefer|like|love|enjoy|would like|want)\b", re.I)
CONSTRAINT_RE = re.compile(r"\b(must|can't|cannot|avoid|don't|no)\b", re.I)
DECISION_RE = re.compile(r"\b(we will|let's|decided|agree to|plan to)\b", re.I)
TODO_RE = re.compile(r"\b(todo|need to|follow up|next step)\b", re.I)


def _dedupe(items: List[str], limit: int) -> List[str]:
    seen = set()
    output: List[str] = []
    for item in items:
        cleaned = item.strip()
        if not cleaned or cleaned.lower() in seen:
            continue
        seen.add(cleaned.lower())
        output.append(cleaned)
        if len(output) >= limit:
            break
    return output


class HeuristicSummarizer:
    def __init__(self, max_items: int = 8, token_method: str = "word"):
        self.max_items = max_items
        self.token_method = token_method

    def summarize(
        self, messages: List[Dict[str, Any]], from_idx: int, to_idx: int
    ) -> SessionSummaryOutput:
        prefs: List[str] = []
        constraints: List[str] = []
        key_facts: List[str] = []
        decisions: List[str] = []
        open_questions: List[str] = []
        todos: List[str] = []

        for message in messages:
            role = message.get("role", "user")
            content = message.get("content", "")
            lowered = content.lower()
            if role == "user":
                if PREF_RE.search(content):
                    prefs.append(content)
                if CONSTRAINT_RE.search(content):
                    constraints.append(content)
                if content.strip().endswith("?"):
                    open_questions.append(content)
            if DECISION_RE.search(lowered):
                decisions.append(content)
            if TODO_RE.search(lowered):
                todos.append(content)
            if role == "assistant" and content:
                key_facts.append(content)

        user_profile = {
            "prefs": _dedupe(prefs, self.max_items),
            "constraints": _dedupe(constraints, self.max_items),
        }

        summary = SessionSummary(
            user_profile=user_profile,
            key_facts=_dedupe(key_facts, self.max_items),
            decisions=_dedupe(decisions, self.max_items),
            open_questions=_dedupe(open_questions, self.max_items),
            todos=_dedupe(todos, self.max_items),
        )
        message_range = MessageRange(from_idx=from_idx, to_idx=to_idx)
        return SessionSummaryOutput(session_summary=summary, message_range_summarized=message_range)

    def estimate_message_tokens(self, message: Dict[str, Any]) -> int:
        return estimate_message_tokens(
            message.get("role", "user"),
            message.get("content", ""),
            method=self.token_method,
        )


class LLMSummarizer:
    def __init__(self, llm_client: LLMClient, max_items: int = 8):
        self.llm_client = llm_client
        self.max_items = max_items

    def summarize(
        self, messages: List[Dict[str, Any]], from_idx: int, to_idx: int
    ) -> SessionSummaryOutput:
        schema_text = json.dumps(SESSION_SUMMARY_SCHEMA, ensure_ascii=True, indent=2)
        message_lines = [
            f"- {msg.get('role', 'user')}: {msg.get('content', '')}"
            for msg in messages
        ]
        prompt = (
            "You are summarizing a conversation into a strict JSON object that must "
            "match the given JSON schema. Return only valid JSON, no extra text.\n\n"
            f"Schema:\n{schema_text}\n\n"
            f"Constraints: each list should contain at most {self.max_items} items.\n"
            f"Message range summarized: from {from_idx} to {to_idx}.\n\n"
            "Messages:\n" + "\n".join(message_lines)
        )

        payload = self.llm_client.generate_json(prompt)
        output = normalize_session_summary_output(
            payload, default_range=MessageRange(from_idx=from_idx, to_idx=to_idx)
        )
        output.message_range_summarized = MessageRange(from_idx=from_idx, to_idx=to_idx)
        return output
