# QA Pipeline

Hệ thống hỏi đáp trên đồ thị tri thức Wikidata, kết hợp LLM với truy xuất đồ thị chủ động (agentic graph retrieval). Project hỗ trợ trả lời từng câu hỏi qua Python hoặc giao diện web Streamlit, đồng thời cung cấp bộ script benchmark và đánh giá trên QALD-10.

## 1. Quy trình hoạt động

Hệ thống xử lý mỗi câu hỏi qua 4 bước:

1. **Nhận diện thực thể:** dùng LLM trích xuất các thực thể chính trong câu hỏi.
2. **Liên kết thực thể:** tìm kiếm và xếp hạng các ứng viên tương ứng trên Wikidata.
3. **Truy xuất đồ thị:** duyệt dữ kiện trên Wikidata theo nhiều vòng lặp để thu thập ngữ cảnh liên quan.
4. **Sinh câu trả lời:** tổng hợp đáp án cuối cùng dựa trên câu hỏi và các dữ kiện đã truy xuất.

## 2. Cấu trúc dự án

```text
aqa-pipeline/
├── src/
│   ├── pipeline.py            # Luồng xử lý chính của hệ thống
│   ├── config.py              # Cấu hình LLM và Wikidata
│   ├── aqa/                   # Các thành phần NER, entity linking và graph retrieval
│   ├── prompts/               # Các template prompt cho từng bước
│   └── utils/                 # LLM client, reranker và hàm tiện ích
├── evals/
│   ├── qald_pipeline.py       # Chạy benchmark hệ thống AQA
│   ├── qald_llm_baseline.py   # Chạy benchmark baseline LLM-only
│   ├── eval_aqa.py            # Đánh giá kết quả pipeline
│   ├── eval_baseline.py       # Đánh giá kết quả baseline
│   ├── eval_entity_linking.py # Đánh giá entity linking
│   ├── eval_by_question_type.py # So sánh theo loại câu hỏi
│   └── eval_utils.py          # Các hàm tính metric và cấu hình đường dẫn
├── app.py                     # Giao diện hỏi đáp Streamlit
├── .streamlit/config.toml     # Cấu hình giao diện Streamlit
├── .env.example               # Mẫu biến môi trường
├── pyproject.toml             # Khai báo project và dependencies
├── uv.lock                    # Khóa phiên bản dependencies
└── README.md
```

## 3. Cài đặt và cấu hình

Yêu cầu: Python 3.12+, [uv](https://docs.astral.sh/uv/) và kết nối Internet (lần chạy đầu sẽ tự tải model reranker).

```bash
uv sync --locked
cp -n .env.example .env
```

Sau đó thực hiện cấu hình:

- Điền `OPENAI_API_KEY` vào file `.env`.
- Khai báo endpoint OpenAI-compatible và tên model bạn muốn sử dụng trong [`src/config.py`](src/config.py) (hỗ trợ cả API bên ngoài lẫn local server).

## 4. Chạy hệ thống

### Chạy thử một câu hỏi

```bash
uv run python -m src.pipeline
```

Hoặc gọi trực tiếp từ Python:

```python
from src.pipeline import AQAPipeline

pipeline = AQAPipeline(strict_errors=True)
result = pipeline.run("What is the capital of France?")
print(result["answer"])
```

### Giao diện web (Streamlit)

```bash
uv run streamlit run app.py
```

Mở trình duyệt tại [http://127.0.0.1:8501](http://127.0.0.1:8501) để đặt câu hỏi, xem từng bước xử lý và tải lại lịch sử phiên làm việc.

## 5. Benchmark và đánh giá (QALD-10)

### Chạy benchmark

```bash
uv run evals/qald_pipeline.py
uv run evals/qald_llm_baseline.py
```

### Đánh giá kết quả

```bash
uv run evals/eval_aqa.py               # EM, Precision, Recall, F1, Hit@1 cho pipeline
uv run evals/eval_baseline.py          # Các metric tương tự cho baseline LLM-only
uv run evals/eval_entity_linking.py    # Đánh giá bước liên kết thực thể
uv run evals/eval_by_question_type.py  # So sánh pipeline và baseline theo loại câu hỏi
```

Đường dẫn dataset và file kết quả mặc định có thể điều chỉnh trong [`evals/eval_utils.py`](evals/eval_utils.py).
