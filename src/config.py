from dataclasses import dataclass


@dataclass
class Config:
    max_context_tokens: int = 10000
    summary_target_ratio: float = 0.6
    summary_max_items: int = 8
    last_n_messages: int = 6
    token_count_method: str = "word"
    memory_store_dir: str = "sessions"
    session_id: str = "demo"
    use_llm: bool = True
    google_model: str = "gemini-2.5-flash"
    google_api_key_env: str = "GOOGLE_API_KEY"
    google_api_key: str = ""
