# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Dong Huu Nguyen Khoa
- MSSV: 2A202604000
- Link repo và commit code đã chạy: repo cá nhân `K5-L34-Track3-DAY18-...-MemorySystems4Agent`, nhánh `main`, commit `76c0ebe` (code của CP1–CP5; log trong `lab/results/` được chạy đúng trên commit này).
- Môi trường thực tế:
  - Python 3.14 (yêu cầu tối thiểu 3.11), macOS (Darwin 25.x).
  - Cài đặt & chạy từ root repo:
    ```bash
    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r lab/config/requirements.txt
    python lab/tools/check_frozen.py
    python lab/tools/test_lab.py lab/tests/autograder -q 2>&1 | tee lab/results/pytest-core.txt
    python lab/tools/test_lab.py lab/tests/student  -q 2>&1 | tee lab/results/pytest-student.txt
    python lab/src/benchmark.py 2>&1 | tee lab/results/benchmark.txt
    ```
  - Toàn bộ phần bắt buộc chạy **offline, không API key**. `python lab/tools/test_lab.py -q` cho 52 passed; `check_frozen.py` báo `FROZEN OK: 39/39`.

## Thiết kế CP1–CP3

**Ba lớp nhớ tách bạch.** Hệ thống phân biệt rõ ba lớp phục vụ ba mục đích khác nhau:

1. *Within-session memory* — lịch sử lượt trong một thread (Baseline chỉ có lớp này).
2. *Persistent memory* — file `User.md` riêng từng user, bền vững qua cả instance mới (lớp tạo ra khả năng recall chéo phiên).
3. *Compact memory* — tóm tắt phần lịch sử cũ trong một thread để giảm ngữ cảnh lặp lại khi hội thoại dài.

**Estimator dùng chung** (`memory_store.estimate_tokens`): chuỗi rỗng/chỉ khoảng trắng → 0, chuỗi có nội dung → `max(1, (len(strip)+3)//4)`. Xác định, không âm, và được cả hai agent dùng chung nên hai cột token so sánh được với nhau. Đây là *proxy* ký tự/4, không phải hóa đơn token của một tokenizer thật.

**`UserProfileStore`.** Mỗi user ánh xạ tới `root_dir/<slug>/User.md`. `path_for` chuẩn hóa NFC rồi thay mọi ký tự ngoài `[0-9A-Za-z_-]` bằng `_` và `strip('_')`; id rỗng sau chuẩn hóa → `ValueError`. Nhờ vậy `../../outside`, `..\outside`, `C:/outside` đều không thoát khỏi thư mục profile. `read_text` trả `""` khi chưa có file; `write_text` ghi *verbatim* (không thêm newline, nên `file_size` khớp byte UTF-8); `edit_text` thay đúng một lần xuất hiện và trả `bool`.

**Định dạng hồ sơ & trích fact.** `User.md` là markdown dạng `- <Nhãn>: <giá trị>` cho tám field trong `PROFILE_FIELDS`; `serialize_profile`/`parse_profile` round-trip được. `extract_profile_updates`:
- Bỏ câu hỏi (chứa `?`).
- Tách câu → tách *mệnh đề* theo dấu phẩy để cô lập đính chính và nhiễu trong cùng một câu.
- Fact đơn trị (tên, nơi ở, nghề, đồ uống, món ăn, thú cưng) xét theo mệnh đề; field dạng danh sách (interests, response_style) xét theo cả câu vì các mục thường trải qua nhiều mệnh đề ("Mình thích Python, AI ứng dụng và …").
- *Correction*: với nơi ở và nghề, mệnh đề chứa phủ định (`không`, `đừng`, `chứ`) bị loại; mệnh đề khẳng định sau cùng thắng ("không còn ở Đà Nẵng, giờ … sống ở Huế" → `Huế`).
- *Nhiễu*: "Hà Nội chỉ là nơi đi họp" không có cue nơi-ở trước địa danh nên bị bỏ; "product manager chỉ là câu đùa" bị chặn bởi marker `câu đùa`/`đùa` trong mệnh đề.
- `merge_profile`: union cho `interests`/`response_style`, ghi đè cho phần còn lại.

**Compact memory** (`CompactMemoryManager`). `append` thêm message, và khi tổng token (summary + messages, cùng estimator) vượt `threshold_tokens` *và* còn message cũ để chuyển đi, nó nén `messages[:-keep]` vào summary rồi tăng `compactions`. `summarize_messages` giữ *câu đầu* mỗi message bị nén và **kế thừa** summary trước đó (prepend), nên fact nói từ sớm (ví dụ tên) vẫn còn sau nhiều lần nén, trong khi summary ngắn hơn hẳn phần lịch sử bị thay thế. `context` trả `messages`/`summary`/`compactions`; thread độc lập, không dùng chung counter.

**Baseline vs Advanced.** Baseline dựng một hồ sơ *tạm trên RAM* từ chính các lượt user của thread hiện tại rồi trả lời → nhớ trong thread, nhưng thread mới rỗng nên quên; không bao giờ tạo `User.md` (`memory_file_size` luôn 0). Advanced theo đúng thứ tự CP3: extract → ghi `User.md` (chỉ khi có fact mới) → append user vào compact → đo prompt (profile + summary + recent, message hiện tại đã nằm trong recent nên không cộng đôi) → sinh response từ hồ sơ bền vững → append assistant → cộng counter.

## Hai bảng benchmark CP4

Dán từ `lab/results/benchmark.txt` (chạy thật, lặp lại y hệt qua hai lần chạy với state sạch).

Standard: 10 conversations / 101 turns / 14 recall questions · Stress: 1 conversation / 16 turns / 3 recall questions.

### Standard benchmark

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | 4238 | 17382 | 0.0 | 1.5 | 0 | 0 |
| Advanced | 10064 | 42416 | 1.0 | 5.0 | 389 | 25 |

### Long-context stress benchmark

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
| --- | --- | --- | --- | --- | --- | --- |
| Baseline | 3278 | 26462 | 0.0 | 1.5 | 0 | 0 |
| Advanced | 3425 | 12097 | 1.0 | 5.0 | 284 | 24 |

**Định nghĩa sáu chỉ số.**
- *Agent tokens only*: tổng `estimate_tokens(user) + estimate_tokens(assistant)` mọi lượt (gồm lượt recall), không cộng lại lịch sử lặp.
- *Prompt tokens processed*: tổng context thực sự dùng ở mỗi lượt — Advanced = profile + summary + recent (mỗi message hiện tại đúng một lần); Baseline = toàn bộ lịch sử thread (không nén).
- *Cross-session recall*: trung bình điểm từng câu; chuẩn hóa **NFC + casefold** rồi chấm đủ=1 / một phần=0.5 / không=0; expected rỗng=0.
- *Response quality* (heuristic 0–5, xác định): `1 + 3·recall`, cộng 0.5 nếu có cấu trúc gọn (`;`/`bullet`/"ngắn gọn"), cộng 0.5 nếu ≤ 320 ký tự; rỗng = 0. **Đây là proxy, không phải đánh giá ngữ nghĩa của một LLM thật.**
- *Memory growth (bytes)*: tổng kích thước `User.md` của các user trong suite (sau − trước); Baseline = 0.
- *Compactions*: tổng số lần nén trên mọi thread của suite, gồm cả thread recall.

**Giao thức thống nhất.** Hai agent nhận cùng conversations, cùng thứ tự. Mỗi conversation nạp vào một training thread (theo `id`); ngay sau đó mỗi câu recall dùng *một thread mới riêng* (`<id>::recall::<i>`); token/prompt/compaction cộng trên *tất cả* thread; memory growth tính cho mọi user. Mỗi suite khởi tạo trong `TemporaryDirectory` + `dataclasses.replace(state_dir=...)` nên hai lần chạy cho kết quả **lặp lại y hệt** (đã `diff` xác nhận). `expected_contains` chỉ đi vào hàm chấm, không bao giờ vào agent (có `SpyAgent` cố định kiểm chứng điều này).

## Phân tích và test CP5

**Recall qua instance mới.** Advanced ghi fact ra `User.md`; instance mới đọc lại từ đĩa và trả lời đúng ở thread chưa từng có lượt nào → recall 1.0 cả hai suite. Baseline mở thread recall mới (rỗng) nên không có gì để nhớ → 0.0. Đây là bằng chứng persistent memory ≠ một dict trên RAM.

**Vì sao Advanced tốn token hơn ở hội thoại ngắn.** Ở Standard, mỗi conversation ngắn (≈10 lượt) nên compact ít có cơ hội tiết kiệm, trong khi Advanced *luôn* mang thêm toàn bộ `User.md` (càng về sau càng đầy đủ) vào prompt mỗi lượt và trả lời recall dài liệt kê mọi fact. Kết quả: prompt 42.4k > 17.4k và agent-tokens 10.1k > 4.2k. Đây là **chi phí của việc nhớ**: đổi token lấy recall.

**Compact đổi prompt load thế nào ở thread dài.** Ở Stress (một thread 16 lượt rất dài), Baseline phải xử lý lại toàn bộ lịch sử mỗi lượt → prompt 26.5k. Advanced nén lịch sử cũ thành summary ngắn + giữ vài message gần nhất → prompt chỉ 12.1k, **nhỏ hơn ~54%**, dù vẫn đạt recall 1.0. Đúng giả thuyết: nén có tác dụng rõ khi và chỉ khi ngữ cảnh đủ dài.

**Memory growth, fact sai, và giới hạn.** Memory growth (389 / 284 bytes) là chi phí lưu trữ thật và chỉ Advanced gánh. Giới hạn cần nêu thẳng:
- *Summary mất thông tin*: nén giữ câu đầu mỗi message, nên chi tiết trong câu sau có thể mất — test prompt-load chỉ chứng minh *giảm token*, không chứng minh *bảo toàn đủ mọi nội dung*.
- *Recall so khớp chuỗi*: một response liệt kê cả giá trị cũ lẫn mới vẫn có thể "ăn điểm" chuỗi mà sai nghĩa; vì vậy test correction kiểm tra **cả giá trị không được xuất hiện** (`đà nẵng`/`hà nội`/`product manager`), không chỉ giá trị đúng.
- *Extraction là heuristic xác định*, phụ thuộc vốn từ (`KNOWN_PROFESSIONS`, địa danh…); cách diễn đạt lạ có thể lọt. Đây là mô phỏng offline để kiểm chứng *memory*, không phải NLP/LLM thật.

**Năm test cá nhân** (`lab/tests/student/test_agents.py`, `make_config` ép `state_dir` vào `tmp_path` và hạ ngưỡng compact):
1. `test_user_markdown_read_write_edit` — tạo/đọc/ghi/edit một lần, `file_size` theo byte, cô lập user, bền vững qua instance mới.
2. `test_compact_trigger` — thread dài phải compact, chỉ giữ phần recent, summary có nội dung, `compactions` khớp `context`.
3. `test_cross_session_recall` — Advanced nhớ qua instance mới; Baseline nhớ trong thread nhưng quên ở thread mới và không tạo `User.md`.
4. `test_compact_reduces_prompt_load_on_long_thread` — `0 < prompt(Advanced) < prompt(Baseline)` trên thread dài.
5. (ngoài 4 test cốt lõi) `test_correction_overwrites_old_fact_and_ignores_noise` — đính chính thay fact cũ; câu hỏi và câu đùa/nơi đi họp không ghi đè fact thật.

**Một lỗi đã tìm và sửa.** Bản đầu trích `interests`/`response_style` theo *mệnh đề*: với câu "Mình thích Python, AI ứng dụng và cà phê sữa đá", cue "thích" nằm ở mệnh đề đầu còn "AI" ở mệnh đề sau, nên "AI" bị bỏ → recall Standard chỉ 0.929 (conv-05 và conv-09 chỉ được 0.5). Sửa bằng cách chuyển phần danh sách sang xét ở *mức câu* (quét cả câu khi có cue, dùng `\bAI\b` phân biệt hoa-thường để tránh khớp "ai" trong từ tiếng Việt). Bằng chứng kiểm lại: recall Standard lên 1.0 ở `lab/results/benchmark.txt`, và 52 test vẫn pass.

## Bonus và tự đánh giá

- **Bonus**: không thực hiện (B1 confidence threshold, B2 memory decay, B3 live mode). `config.confidence_threshold` có sẵn trong scaffold nhưng chưa được dùng làm tính năng có đối chứng, nên không tự nhận điểm.
- **Tự chấm điểm bắt buộc** (căn cứ test chạy thật + mô tả thiết kế):
  - C1 estimator 5/5 · C2 CRUD & path 10/10 · C3 compact 15/15 · C4 Baseline 10/10 · C5 persistent recall 15/15 · C6 correction/nhiễu/isolation 10/10 · C7 metric 10/10 · C8 benchmark protocol 10/10 · C9 test cá nhân 5/5 · C10 báo cáo & bằng chứng 10/10.
  - **Tạm tính: 100/100 bắt buộc, 0/10 bonus.** Số test pass không tự động thành điểm đầy đủ — TA vẫn đọc code và vấn đáp; đây chỉ là tự đánh giá.

## AI, tài liệu tham khảo và khó khăn

- **Công cụ AI**: dùng Claude Code (Anthropic, model Opus) để sinh code scaffold, viết test cá nhân và soạn báo cáo. Mọi output đã được chạy lại và kiểm chứng bằng autograder cố định (27 cp1–cp4), test cá nhân (5), `check_frozen.py` và hai lần chạy benchmark đối chiếu `diff`. Tôi (tác giả) chịu trách nhiệm hiểu và giải thích được từng quyết định thiết kế nêu trên; không có số liệu nào được điền tay mà không có log tương ứng.
- **Tài liệu tham khảo**: tài liệu đề trong `docs/` (`contracts.md`, `CHECKPOINTS.md`, `RUBRIC.md`, `student_guide.md`) và helper cho sẵn (`vi_text.py`, `config.py`, `model_provider.py`).
- **Khó khăn & quyết định tự giải thích được**: (1) tách fact danh-sách khỏi fact đơn-trị để vừa xử lý correction theo mệnh đề vừa gom được "Python, AI" rải qua nhiều mệnh đề; (2) cân bằng "giữ fact cũ" với "summary phải ngắn" bằng cách chỉ giữ câu đầu mỗi message khi nén và kế thừa summary trước; (3) chống đếm đôi token bằng cách đo prompt sau khi đã append message hiện tại vào recent.
