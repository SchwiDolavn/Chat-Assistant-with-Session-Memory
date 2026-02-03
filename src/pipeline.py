from typing import Dict, Any, Optional, Tuple

from .config import Config
from .llm_base import LLMClient
from .memory import SessionMemory
from .query_understanding import understand_query
from .summarizer import HeuristicSummarizer, LLMSummarizer


def construct_final_prompt(query_output: Dict[str, Any]) -> str:
    return (
        "You are a helpful assistant.\n\n"
        f"{query_output['final_augmented_context']}\n\n"
        f"User query (rewritten if needed): {query_output['rewritten_query']}"
    )


def process_user_query(
    session: SessionMemory,
    query: str,
    config: Config,
    llm_client: Optional[LLMClient] = None,
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any], str]:
    session.add_message("user", query)
    summarizer = (
        LLMSummarizer(llm_client, max_items=config.summary_max_items)
        if llm_client
        else HeuristicSummarizer(
            max_items=config.summary_max_items, token_method=config.token_count_method
        )
    )
    summary_output = session.maybe_summarize(
        max_context_tokens=config.max_context_tokens,
        token_method=config.token_count_method,
        summarizer=summarizer,
        summary_target_ratio=config.summary_target_ratio,
    )
    recent_messages = session.get_recent_messages(config.last_n_messages)
    query_output = understand_query(
        query, recent_messages, session.latest_summary(), llm_client=llm_client
    )
    final_prompt = construct_final_prompt(query_output.to_dict())
    session.save()
    return (
        summary_output.to_dict() if summary_output else None,
        query_output.to_dict(),
        final_prompt,
    )
