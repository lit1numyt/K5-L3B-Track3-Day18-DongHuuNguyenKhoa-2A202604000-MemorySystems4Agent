from __future__ import annotations

import json
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Đọc dataset hội thoại từ JSON, giữ nguyên byte của bản đề."""

    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def recall_points(answer: str, expected: list[str]) -> float:
    """Chấm recall 0 / 0.5 / 1 sau khi chuẩn hoá NFC + casefold.

    - Có đủ mọi chuỗi kỳ vọng -> 1
    - Có một phần -> 0.5
    - Không có, hoặc danh sách kỳ vọng rỗng -> 0
    """

    if not expected:
        return 0.0
    answer_norm = _norm(answer)
    hits = sum(1 for item in expected if _norm(item) in answer_norm)
    if hits == len(expected):
        return 1.0
    return 0.5 if hits > 0 else 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Điểm chất lượng heuristic trong [0, 5] cho chế độ offline.

    Công thức (KHÔNG phải đánh giá ngữ nghĩa của một LLM thật):
    - Rỗng -> 0.
    - Nền 1 điểm vì có trả lời, cộng tối đa 3 điểm theo recall (0 / 1.5 / 3).
    - +0.5 nếu câu trả lời có cấu trúc gọn (dùng bullet/dấu `;` hoặc nhắc "ngắn gọn").
    - +0.5 nếu độ dài vừa phải (<= 320 ký tự) để thưởng sự súc tích.
    Giới hạn: đây chỉ là proxy xác định, không phản ánh độ trôi chảy hay đúng ngữ cảnh thật.
    """

    if not answer or not answer.strip():
        return 0.0
    score = 1.0 + 3.0 * recall_points(answer, expected)
    lowered = answer.lower()
    if ";" in answer or "bullet" in lowered or "ngắn gọn" in lowered:
        score += 0.5
    if len(answer) <= 320:
        score += 0.5
    return max(0.0, min(5.0, score))


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Đo một agent trên nhiều conversation theo giao thức thống nhất.

    1. Nạp các turn của một conversation vào training thread riêng (theo conversation id).
    2. Ngay sau đó hỏi từng câu recall, mỗi câu một thread mới chưa có message nào.
    3. Cộng token/prompt/compaction của TẤT CẢ thread (training + recall) trong suite.
    4. Memory growth = tổng kích thước hồ sơ các user trong suite sau trừ trước.
    `expected_contains` chỉ đi vào hàm chấm, không bao giờ đưa vào agent.
    """

    users: list[str] = []
    for conversation in conversations:
        if conversation["user_id"] not in users:
            users.append(conversation["user_id"])
    before = {user: agent.memory_file_size(user) for user in users}

    threads: set[str] = set()
    recall_scores: list[float] = []
    qualities: list[float] = []

    for conversation in conversations:
        user_id = conversation["user_id"]
        train_thread = conversation["id"]
        for turn in conversation["turns"]:
            agent.reply(user_id, train_thread, turn)
            threads.add(train_thread)
        for index, question in enumerate(conversation.get("recall_questions", [])):
            recall_thread = f"{train_thread}::recall::{index}"
            result = agent.reply(user_id, recall_thread, question["question"])
            threads.add(recall_thread)
            answer = result["response"] if isinstance(result, dict) else str(result)
            expected = question.get("expected_contains", [])
            recall_scores.append(recall_points(answer, expected))
            qualities.append(heuristic_quality(answer, expected))

    after = {user: agent.memory_file_size(user) for user in users}
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(thread) for thread in threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(thread) for thread in threads),
        recall_score=round(sum(recall_scores) / len(recall_scores), 3) if recall_scores else 0.0,
        response_quality=round(sum(qualities) / len(qualities), 3) if qualities else 0.0,
        memory_growth_bytes=sum(after[user] - before[user] for user in users),
        compactions=sum(agent.compaction_count(thread) for thread in threads),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """In bảng markdown với sáu chỉ số theo đúng nhãn trong README."""

    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    row.agent_name,
                    str(row.agent_tokens_only),
                    str(row.prompt_tokens_processed),
                    str(row.recall_score),
                    str(row.response_quality),
                    str(row.memory_growth_bytes),
                    str(row.compactions),
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def _run_suite(title: str, conversations: list[dict[str, Any]], config) -> str:
    """Chạy cả hai agent trên một suite với state tạm riêng, trả về bảng so sánh."""

    rows: list[BenchmarkRow] = []
    with tempfile.TemporaryDirectory() as tmp:
        suite_config = replace(config, state_dir=Path(tmp))
        for name, factory in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
            agent = factory(suite_config, force_offline=True)
            rows.append(run_agent_benchmark(name, agent, conversations, suite_config))
    return f"## {title}\n\n{format_rows(rows)}"


def main() -> None:
    config = load_config(Path(__file__).resolve().parents[2])
    data_dir = config.base_dir / "lab/raw-data"

    standard = load_conversations(data_dir / "conversations.json")
    stress = load_conversations(data_dir / "advanced_long_context.json")

    standard_turns = sum(len(c["turns"]) for c in standard)
    standard_recall = sum(len(c.get("recall_questions", [])) for c in standard)
    stress_turns = sum(len(c["turns"]) for c in stress)
    stress_recall = sum(len(c.get("recall_questions", [])) for c in stress)

    print("# Memory Systems Benchmark (offline)\n")
    print(
        f"Standard: {len(standard)} conversations / {standard_turns} turns / {standard_recall} recall questions"
    )
    print(
        f"Stress:   {len(stress)} conversation / {stress_turns} turns / {stress_recall} recall questions\n"
    )
    print(_run_suite("Standard benchmark", standard, config))
    print()
    print(_run_suite("Long-context stress benchmark", stress, config))


if __name__ == "__main__":
    main()
