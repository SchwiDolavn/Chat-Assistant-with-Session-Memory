# Chat Assistant with Session Memory

Demo CLI backend cho chat assistant với session memory, query understanding, và structured outputs.

## Cài đặt

Yêu cầu Python 3.9+.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Thiết lập biến môi trường (đọc từ `.env`):

```bash
set GOOGLE_API_KEY=YOUR_KEY
set GOOGLE_MODEL=gemini-2.5-flash
```

Override model bằng CLI:

```bash
python main.py --google-model gemini-2.5-flash
```

## Cách chạy demo

```bash
python main.py --demo all
```

```bash
python main.py --demo memory --max-context-tokens 400
python main.py --demo ambiguity
```

Ghi chú:
- `--max-context-tokens` là ngưỡng kích hoạt tóm tắt (muốn lớn, dùng `10000`).
- Session memory lưu vào `sessions/` dưới dạng JSON.
- Có thể tắt LLM để dùng heuristic: `--no-llm`.

## Sơ đồ pipeline

```
User Query
   │
   ▼
Session Memory (append + token count)
   │
   ├─ if over threshold → Summarize → store summary
   │
   ▼
Query Understanding (rewrite + ambiguity + clarifying)
   │
   ▼
Context Augmentation (recent messages + memory)
   │
   ▼
Final Prompt → LLM Response
```

## Thư mục sessions

`sessions/` lưu **bộ nhớ ngắn hạn** của phiên làm việc:
- `sessions/<session_id>.json`: messages gần nhất, summary hiện tại, history summary, offset

## Giải thích từng file trong src/

- `__init__.py`: đánh dấu `src` là một package.
- `config.py`: định nghĩa cấu hình (ngưỡng context, model, API key env, ...).
- `llm_base.py`: interface chung cho LLM (generate_text / generate_json).
- `llm_gemini.py`: triển khai LLM Gemini (đọc API key + gọi API).
- `memory.py`: quản lý session memory + lưu/đọc từ `sessions/`.
- `pipeline.py`: ghép các bước memory → query understanding → prompt.
- `query_understanding.py`: rewrite/paraphrase, chọn memory fields, clarifying questions.
- `schemas.py`: schema JSON cho summary + query understanding, hàm normalize.
- `summarizer.py`: tóm tắt bằng Gemini hoặc heuristic.
- `utils.py`: các hàm tiện ích (token count, read jsonl/json, format).


## Structured outputs

**Session summary output**
```json
{
  "session_summary": {
    "user_profile": {
      "prefs": [],
      "constraints": []
    },
    "key_facts": [],
    "decisions": [],
    "open_questions": [],
    "todos": []
  },
  "message_range_summarized": {
    "from": 0,
    "to": 42
  }
}
```

**Query understanding output**
```json
{
  "original_query": "...",
  "is_ambiguous": true,
  "rewritten_query": "...",
  "needed_context_from_memory": [
    "user_profile.prefs",
    "open_questions"
  ],
  "clarifying_questions": [
    "...",
    "..."
  ],
  "final_augmented_context": "..."
}
```

## Test data

`test_data/` (JSONL hoặc JSON array):
- `long_conversation.jsonl`: dùng để test memory
- `ambiguous_queries.jsonl`: các query mơ hồ
- `mixed_session.jsonl`: session ngắn

## Assumptions / Limitations

- Token counting dùng heuristic (`word` hoặc `char`), không dùng tokenizer thật.
- Cần Google Gemini API để chạy LLM summarization + query understanding.
- Clarifying questions có thể hơi generic với query thiếu ngữ cảnh.



