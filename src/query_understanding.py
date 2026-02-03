import json
import re
from typing import Dict, Any, List, Tuple, Optional

from .llm_base import LLMClient
from .schemas import (
    QueryUnderstandingOutput,
    QUERY_UNDERSTANDING_SCHEMA,
    normalize_query_understanding_output,
)
from .utils import format_messages


AMBIGUOUS_PRONOUNS = {
    "it",
    "that",
    "this",
    "they",
    "them",
    "those",
    "these",
    "something",
    "thing",
    "stuff",
}

VAGUE_PATTERNS = [
    re.compile(r"\bhelp\b", re.I),
    re.compile(r"\bfix\b", re.I),
    re.compile(r"\bdo it\b", re.I),
    re.compile(r"\bwhat about\b", re.I),
    re.compile(r"\bmake it\b", re.I),
]


def detect_ambiguity(query: str) -> Tuple[bool, List[str]]:
    reasons: List[str] = []
    words = re.findall(r"[A-Za-z0-9']+", query.lower())
    if len(words) < 5:
        reasons.append("query_too_short")
    if any(word in AMBIGUOUS_PRONOUNS for word in words):
        reasons.append("pronoun_without_reference")
    if any(pattern.search(query) for pattern in VAGUE_PATTERNS):
        reasons.append("vague_request")
    return len(reasons) > 0, reasons


def rewrite_query(
    original_query: str,
    recent_messages: List[Dict[str, Any]],
    memory_summary: Optional[Dict[str, Any]],
    is_ambiguous: bool,
) -> str:
    if not is_ambiguous:
        return original_query

    topic_hint = ""
    for message in reversed(recent_messages[:-1]):
        if message.get("content"):
            topic_hint = message["content"]
            break

    if not topic_hint and memory_summary:
        facts = memory_summary.get("session_summary", {}).get("key_facts", [])
        if facts:
            topic_hint = facts[0]

    if not topic_hint:
        return f"{original_query} (please provide more detail)"

    return f"{original_query} (referring to: {topic_hint})"


def select_memory_fields(query: str, memory_summary: Optional[Dict[str, Any]]) -> List[str]:
    if not memory_summary:
        return []
    needed: List[str] = []
    lowered = query.lower()
    if any(term in lowered for term in ["prefer", "like", "option", "choice"]):
        needed.append("user_profile.prefs")
    if any(term in lowered for term in ["must", "limit", "budget", "constraint"]):
        needed.append("user_profile.constraints")
    if any(term in lowered for term in ["decide", "decision"]):
        needed.append("decisions")
    if any(term in lowered for term in ["next step", "todo", "follow up"]):
        needed.append("todos")
    if any(term in lowered for term in ["what about", "that", "this", "it"]):
        needed.append("open_questions")
        needed.append("key_facts")
    return sorted(set(needed))


def build_augmented_context(
    recent_messages: List[Dict[str, Any]],
    memory_summary: Optional[Dict[str, Any]],
    needed_fields: List[str],
) -> str:
    memory_lines: List[str] = []
    if memory_summary and needed_fields:
        summary = memory_summary.get("session_summary", {})
        memory_lines.append("Session memory:")
        for field in needed_fields:
            if field == "user_profile.prefs":
                memory_lines.append(
                    f"- user_profile.prefs: {summary.get('user_profile', {}).get('prefs', [])}"
                )
            elif field == "user_profile.constraints":
                memory_lines.append(
                    f"- user_profile.constraints: {summary.get('user_profile', {}).get('constraints', [])}"
                )
            else:
                memory_lines.append(f"- {field}: {summary.get(field, [])}")

    context_messages = format_messages(recent_messages)
    if memory_lines:
        return "\n".join(memory_lines) + "\n\nRecent messages:\n" + context_messages
    return "Recent messages:\n" + context_messages


def clarifying_questions(query: str, is_ambiguous: bool) -> List[str]:
    if not is_ambiguous:
        return []
    questions: List[str] = []
    if any(word in AMBIGUOUS_PRONOUNS for word in query.lower().split()):
        questions.append("What specific item or topic are you referring to?")
    if "help" in query.lower() or "fix" in query.lower():
        questions.append("What outcome do you want or what is failing?")
    questions.append("Are there any constraints or preferences to keep in mind?")
    return questions[:3]


def understand_query(
    query: str,
    recent_messages: List[Dict[str, Any]],
    memory_summary: Optional[Dict[str, Any]],
    llm_client: Optional[LLMClient] = None,
) -> QueryUnderstandingOutput:
    if llm_client:
        return understand_query_llm(query, recent_messages, memory_summary, llm_client)

    is_ambiguous, _reasons = detect_ambiguity(query)
    rewritten = rewrite_query(query, recent_messages, memory_summary, is_ambiguous)
    needed_fields = select_memory_fields(query, memory_summary)
    augmented = build_augmented_context(recent_messages, memory_summary, needed_fields)
    questions = clarifying_questions(query, is_ambiguous)

    return QueryUnderstandingOutput(
        original_query=query,
        is_ambiguous=is_ambiguous,
        rewritten_query=rewritten,
        needed_context_from_memory=needed_fields,
        clarifying_questions=questions,
        final_augmented_context=augmented,
    )


def understand_query_llm(
    query: str,
    recent_messages: List[Dict[str, Any]],
    memory_summary: Optional[Dict[str, Any]],
    llm_client: LLMClient,
) -> QueryUnderstandingOutput:
    schema_text = json.dumps(QUERY_UNDERSTANDING_SCHEMA, ensure_ascii=True, indent=2)
    prompt = (
        "You are a query understanding engine. Return ONLY valid JSON that matches the "
        "given JSON schema. Do not include markdown or explanations.\n\n"
        f"Schema:\n{schema_text}\n\n"
        "Rules:\n"
        "- If the query is ambiguous, set is_ambiguous=true and rewrite it.\n"
        "- If still unclear after rewriting, provide 1-3 clarifying questions.\n"
        "- needed_context_from_memory must be a list of keys from:\n"
        "  ['user_profile.prefs','user_profile.constraints','key_facts','decisions','open_questions','todos']\n"
        "- final_augmented_context can be empty; it will be recomputed.\n\n"
        f"Original query:\n{query}\n\n"
        f"Recent messages:\n{format_messages(recent_messages)}\n\n"
        f"Session memory summary (JSON):\n{json.dumps(memory_summary or {}, ensure_ascii=True, indent=2)}\n"
    )

    payload = llm_client.generate_json(prompt)
    output = normalize_query_understanding_output(payload, original_query=query)
    augmented = build_augmented_context(
        recent_messages, memory_summary, output.needed_context_from_memory
    )
    output.final_augmented_context = augmented
    return output
