from dataclasses import dataclass, asdict
from typing import List, Dict, Any


SESSION_SUMMARY_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["session_summary", "message_range_summarized"],
    "properties": {
        "session_summary": {
            "type": "object",
            "required": [
                "user_profile",
                "key_facts",
                "decisions",
                "open_questions",
                "todos",
            ],
            "properties": {
                "user_profile": {
                    "type": "object",
                    "required": ["prefs", "constraints"],
                    "properties": {
                        "prefs": {"type": "array", "items": {"type": "string"}},
                        "constraints": {"type": "array", "items": {"type": "string"}},
                    },
                },
                "key_facts": {"type": "array", "items": {"type": "string"}},
                "decisions": {"type": "array", "items": {"type": "string"}},
                "open_questions": {"type": "array", "items": {"type": "string"}},
                "todos": {"type": "array", "items": {"type": "string"}},
            },
        },
        "message_range_summarized": {
            "type": "object",
            "required": ["from", "to"],
            "properties": {"from": {"type": "integer"}, "to": {"type": "integer"}},
        },
    },
}


QUERY_UNDERSTANDING_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": [
        "original_query",
        "is_ambiguous",
        "rewritten_query",
        "needed_context_from_memory",
        "clarifying_questions",
        "final_augmented_context",
    ],
    "properties": {
        "original_query": {"type": "string"},
        "is_ambiguous": {"type": "boolean"},
        "rewritten_query": {"type": "string"},
        "needed_context_from_memory": {
            "type": "array",
            "items": {"type": "string"},
        },
        "clarifying_questions": {
            "type": "array",
            "items": {"type": "string"},
        },
        "final_augmented_context": {"type": "string"},
    },
}


@dataclass
class MessageRange:
    from_idx: int
    to_idx: int

    def to_dict(self) -> Dict[str, int]:
        return {"from": self.from_idx, "to": self.to_idx}


@dataclass
class SessionSummary:
    user_profile: Dict[str, List[str]]
    key_facts: List[str]
    decisions: List[str]
    open_questions: List[str]
    todos: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SessionSummaryOutput:
    session_summary: SessionSummary
    message_range_summarized: MessageRange

    def to_dict(self) -> Dict[str, Any]:
        return {
            "session_summary": self.session_summary.to_dict(),
            "message_range_summarized": self.message_range_summarized.to_dict(),
        }


@dataclass
class QueryUnderstandingOutput:
    original_query: str
    is_ambiguous: bool
    rewritten_query: str
    needed_context_from_memory: List[str]
    clarifying_questions: List[str]
    final_augmented_context: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def normalize_session_summary_output(
    payload: Dict[str, Any], default_range: MessageRange
) -> SessionSummaryOutput:
    summary = payload.get("session_summary", {})
    user_profile = summary.get("user_profile", {})
    prefs = user_profile.get("prefs", [])
    constraints = user_profile.get("constraints", [])
    message_range = payload.get("message_range_summarized", {})
    from_idx = message_range.get("from", default_range.from_idx)
    to_idx = message_range.get("to", default_range.to_idx)

    session_summary = SessionSummary(
        user_profile={
            "prefs": prefs if isinstance(prefs, list) else [],
            "constraints": constraints if isinstance(constraints, list) else [],
        },
        key_facts=summary.get("key_facts", [])
        if isinstance(summary.get("key_facts", []), list)
        else [],
        decisions=summary.get("decisions", [])
        if isinstance(summary.get("decisions", []), list)
        else [],
        open_questions=summary.get("open_questions", [])
        if isinstance(summary.get("open_questions", []), list)
        else [],
        todos=summary.get("todos", []) if isinstance(summary.get("todos", []), list) else [],
    )

    return SessionSummaryOutput(
        session_summary=session_summary,
        message_range_summarized=MessageRange(from_idx=from_idx, to_idx=to_idx),
    )


def normalize_query_understanding_output(
    payload: Dict[str, Any], original_query: str
) -> QueryUnderstandingOutput:
    rewritten = payload.get("rewritten_query", original_query)
    needed = payload.get("needed_context_from_memory", [])
    clarifying = payload.get("clarifying_questions", [])

    return QueryUnderstandingOutput(
        original_query=payload.get("original_query", original_query),
        is_ambiguous=bool(payload.get("is_ambiguous", False)),
        rewritten_query=rewritten if isinstance(rewritten, str) else original_query,
        needed_context_from_memory=needed if isinstance(needed, list) else [],
        clarifying_questions=clarifying if isinstance(clarifying, list) else [],
        final_augmented_context=payload.get("final_augmented_context", ""),
    )
