import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv

from src.config import Config
from src.llm_gemini import build_gemini_client
from src.memory import SessionMemory
from src.pipeline import process_user_query
from src.summarizer import HeuristicSummarizer, LLMSummarizer
from src.utils import read_jsonl


def print_json(label: str, payload: dict) -> None:
    print(f"\n{label}")
    print(json.dumps(payload, ensure_ascii=True, indent=2))


def run_session_memory_demo(log_path: str, config: Config, llm_client=None) -> None:
    session = SessionMemory(config.session_id, config.memory_store_dir)
    session.reset()

    summarizer = (
        LLMSummarizer(llm_client, max_items=config.summary_max_items)
        if llm_client
        else HeuristicSummarizer(
            max_items=config.summary_max_items, token_method=config.token_count_method
        )
    )
    messages = read_jsonl(log_path)

    print("=" * 80)
    print("Flow 1 - Session Memory Trigger")
    print("=" * 80)
    for idx, message in enumerate(messages):
        session.add_message(
            message.get("role", "user"),
            message.get("content", ""),
            message.get("timestamp"),
        )
        size = session.context_size(token_method=config.token_count_method)
        print(f"Message {idx:02d} | context_size={size}")

        summary_output = session.maybe_summarize(
            max_context_tokens=config.max_context_tokens,
            token_method=config.token_count_method,
            summarizer=summarizer,
            summary_target_ratio=config.summary_target_ratio,
        )
        if summary_output:
            print_json("Session summary (structured)", summary_output.to_dict())

    session.save()


def run_ambiguous_query_demo(log_path: str, config: Config, llm_client=None) -> None:
    session = SessionMemory(config.session_id, config.memory_store_dir)
    session.reset()

    messages = read_jsonl(log_path)
    print("\n" + "=" * 80)
    print("Flow 2 - Ambiguous Query Handling")
    print("=" * 80)
    for idx, message in enumerate(messages):
        role = message.get("role", "user")
        content = message.get("content", "")
        if role != "user":
            session.add_message(role, content, message.get("timestamp"))
            continue

        summary_output, query_output, final_prompt = process_user_query(
            session, content, config, llm_client=llm_client
        )

        print(f"\nQuery {idx:02d}: {content}")
        if summary_output:
            print_json("Session summary (structured)", summary_output)
        print_json("Query understanding (structured)", query_output)
        print("\nFinal prompt:\n" + final_prompt)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Chat assistant demo (Gemini)")
    parser.add_argument(
        "--demo",
        choices=["memory", "ambiguity", "all"],
        default="all",
        help="Which demo flow to run",
    )
    parser.add_argument(
        "--memory-log",
        default=str(Path("test_data") / "long_conversation.jsonl"),
        help="JSONL conversation log for memory demo",
    )
    parser.add_argument(
        "--ambiguity-log",
        default=str(Path("test_data") / "ambiguous_queries.jsonl"),
        help="JSONL conversation log for ambiguity demo",
    )
    parser.add_argument("--session-id", default="demo", help="Session identifier")
    parser.add_argument(
        "--max-context-tokens",
        type=int,
        default=400,
        help="Context size threshold before summarization",
    )
    parser.add_argument(
        "--token-count-method",
        choices=["word", "char"],
        default="word",
        help="Token counting heuristic",
    )
    parser.add_argument(
        "--summary-target-ratio",
        type=float,
        default=0.6,
        help="Target ratio of context to keep after summarization",
    )
    parser.add_argument(
        "--google-model",
        default="",
        help="Google Gemini model name (overrides env)",
    )
    parser.add_argument(
        "--google-api-key",
        default="",
        help="Google API key (overrides env)",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Disable LLM usage (fallback heuristics)",
    )
    return parser


def main() -> None:
    load_dotenv()
    args = build_arg_parser().parse_args()

    google_model = args.google_model or os.getenv("GOOGLE_MODEL", "gemini-2.0-flash")
    config = Config(
        max_context_tokens=args.max_context_tokens,
        token_count_method=args.token_count_method,
        summary_target_ratio=args.summary_target_ratio,
        session_id=args.session_id,
        use_llm=not args.no_llm,
        google_model=google_model,
        google_api_key=args.google_api_key,
    )

    llm_client = None
    if config.use_llm:
        try:
            llm_client = build_gemini_client(
                api_key_env=config.google_api_key_env,
                model=config.google_model,
                api_key_override=config.google_api_key,
            )
        except ValueError as exc:
            raise SystemExit(str(exc))

    if args.demo in {"memory", "all"}:
        run_session_memory_demo(args.memory_log, config, llm_client=llm_client)
    if args.demo in {"ambiguity", "all"}:
        run_ambiguous_query_demo(args.ambiguity_log, config, llm_client=llm_client)


if __name__ == "__main__":
    main()