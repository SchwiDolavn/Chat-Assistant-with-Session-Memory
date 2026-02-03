import json
import os
from typing import Any, Dict, Optional

import google.generativeai as genai


class GeminiClient:
    def __init__(self, api_key: str, model: str = "gemini-2.5-flash"):
        if not api_key:
            raise ValueError("Missing Google API key.")
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model)

    def generate_text(self, prompt: str) -> str:
        response = self.model.generate_content(prompt)
        return getattr(response, "text", "") or ""

    def generate_json(self, prompt: str) -> Dict[str, Any]:
        response = self.model.generate_content(
            prompt
            + "\n\nReturn only valid JSON. Do not include markdown or extra text."
        )
        text = getattr(response, "text", "") or ""
        return _safe_json_loads(text)


def _safe_json_loads(text: str) -> Dict[str, Any]:
    if not text:
        return {}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                return {}
        return {}


def build_gemini_client(
    api_key_env: str,
    model: str,
    api_key_override: Optional[str] = None,
) -> GeminiClient:
    api_key = api_key_override or os.getenv(api_key_env, "")
    if not api_key:
        raise ValueError(
            f"Missing Google API key. Set {api_key_env} or pass api_key_override."
        )
    return GeminiClient(api_key=api_key, model=model)
