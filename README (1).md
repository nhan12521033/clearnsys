# Adaptive Code Learning System

Hệ thống luyện lập trình cá nhân hoá theo trình độ sinh viên, sử dụng 3 AI agent và Streamlit.

## Cấu trúc dự án

```
adaptive_learning/
├── app.py                          # Streamlit UI chính
├── requirements.txt
├── .env.example                    # Mẫu cấu hình
├── data/                           # SQLite database (tự tạo)
└── core/
    ├── config/
    │   └── settings.py             # Cấu hình toàn cục từ .env
    ├── models/
    │   └── schemas.py              # KCStatus, StudentProfile, FeedbackPayload, ...
    ├── orchestrator/
    │   └── orchestrator.py         # Bộ điều khiển 3 agent
    ├── agents/
    │   ├── agent1/
    │   │   └── assessment_agent.py # Chẩn đoán trình độ + phân tích KC
    │   ├── agent2/
    │   │   └── exercise_agent.py   # Sinh bài tập thích ứng
    │   └── agent3/
    │       └── grading_agent.py    # Chấm bài theo KC + lời khuyên
    └── storage/
        └── database.py             # SQLite persistence
```

## Cài đặt

```bash
# 1. Clone / copy project
cd adaptive_learning

# 2. Tạo môi trường ảo (khuyến nghị)
python -m venv venv
source venv/bin/activate      # Linux/Mac
venv\Scripts\activate         # Windows

# 3. Cài thư viện
pip install -r requirements.txt

# 4. Cấu hình API key
cp .env.example .env
# Mở .env và điền GROQ_API_KEY=gsk_...

# 5. Chạy
streamlit run app.py
```

## Luồng hệ thống

```
Sinh viên
    │ chọn ngôn ngữ
    ▼
[Agent 1 — Assessment]
    │ sinh câu hỏi chẩn đoán
    │ phân tích bài làm → StudentProfile (kc_map)
    ▼
[Agent 2 — Exercise Generator]
    │ nhận weak KCs + level
    │ sinh bài tập phù hợp (tối đa 3 lần nếu chất lượng thấp)
    ▼
Sinh viên làm bài (gõ code / upload file)
    ▼
[Agent 3 — KC Grader]
    │ chấm từng KC: đúng/sai, lỗi cụ thể, lời khuyên
    │ tính FeedbackPayload
    │ apply_to_profile() → cập nhật StudentProfile
    ▼
[Orchestrator — next_step()]
    │ quyết định: bài mới / retry / ôn prerequisite / nâng level / kết thúc
    └──────────────────────────────────────────────► loop về Agent 2
```

## Chế độ hoạt động

| Trạng thái GROQ_API_KEY | Agent 1 | Agent 2 | Agent 3 |
|------------------------|---------|---------|---------|
| Có key                 | LLM (câu hỏi tự nhiên, chấm thông minh) | LLM (bài đa dạng, self-check chất lượng) | LLM (phân tích sâu từng dòng code) |
| Không có key           | Rule-based (keyword matching) | Template cố định | Rule-based (keyword patterns) |

Hệ thống hoạt động **đầy đủ không cần API key** — chỉ kém chính xác hơn.

## Data Models

### StudentProfile
Hồ sơ học tập của sinh viên. Chứa `kc_map: Dict[kc_id, KCStatus]`.

### KCStatus
Trạng thái từng Knowledge Component. `level` từ 0 (NOT_SEEN) đến 3 (MASTERED).
Tự động tính lại `level` dựa trên `accuracy()` sau mỗi `update_after_attempt()`.

### FeedbackPayload
Kết quả chấm bài từ Agent 3. Method `apply_to_profile()` là bridge Agent3 → Agent1.
`next_action` cho Orchestrator biết bước tiếp theo: retry / advance / review / complete.

## KC Catalog

Hệ thống có sẵn bộ KC cho 3 ngôn ngữ:
- **Java**: 13 KC (Variables → Loop → Array → Method → List → Map → OOP → Stream → Exception)
- **Python**: 12 KC (Variables → Loop → List → Dict → Function → Class → Exception → File)
- **C++**: 8 KC (Variables → Loop → Array → Pointer → Vector → Function → Class → Inherit)

## Database

SQLite lưu tại `data/learning.db` (tự tạo khi chạy lần đầu).
3 bảng: `students`, `sessions`, `feedback_history`.

## Mở rộng

Để thêm ngôn ngữ mới: thêm vào `KC_CATALOG` trong `assessment_agent.py`, thêm templates trong `exercise_agent.py`, thêm `KC_PATTERNS` trong `grading_agent.py`.

Để thay LLM: đổi `AGENT*_MODEL` trong `.env`. Hỗ trợ tất cả model GROQ.
