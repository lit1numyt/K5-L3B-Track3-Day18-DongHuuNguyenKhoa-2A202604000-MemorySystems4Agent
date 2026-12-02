from __future__ import annotations

import unicodedata
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import UserProfileStore


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def _answer(agent, user: str, thread: str, message: str) -> str:
    result = agent.reply(user, thread, message)
    assert isinstance(result, dict), "reply phải trả về dict"
    assert isinstance(result.get("response"), str), "reply['response'] phải là chuỗi"
    return _norm(result["response"])


def make_config(tmp_path: Path):
    """Config cô lập cho test: state trong tmp_path, ngưỡng compact nhỏ để nén nhanh."""

    config = load_config(tmp_path)
    config.state_dir = tmp_path / "state"
    config.state_dir.mkdir(parents=True, exist_ok=True)
    config.compact_threshold_tokens = 60
    config.compact_keep_messages = 2
    return config


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """`User.md` tạo được, đọc lại đúng, edit chỉ thay một lần, và cô lập giữa user."""

    store = UserProfileStore(tmp_path / "profiles")

    # Chưa có file -> trả chuỗi rỗng, không nổ lỗi.
    assert store.read_text("alice") == ""

    path = store.write_text("alice", "Nơi ở: Huế và Huế")
    assert Path(path).exists()
    assert store.read_text("alice") == "Nơi ở: Huế và Huế"
    assert store.file_size("alice") == len("Nơi ở: Huế và Huế".encode("utf-8"))

    # Edit thay đúng lần xuất hiện đầu tiên.
    assert store.edit_text("alice", "Huế", "Đà Lạt") is True
    assert store.read_text("alice") == "Nơi ở: Đà Lạt và Huế"
    # Không tìm thấy chuỗi -> trả False, nội dung giữ nguyên.
    assert store.edit_text("alice", "Nha Trang", "Vinh") is False
    assert store.read_text("alice") == "Nơi ở: Đà Lạt và Huế"

    # User khác không dùng chung file.
    store.write_text("bob", "Nơi ở: Nha Trang")
    assert store.read_text("alice") == "Nơi ở: Đà Lạt và Huế"
    assert store.read_text("bob") == "Nơi ở: Nha Trang"

    # Đọc lại bằng instance mới (bền vững trên đĩa).
    assert UserProfileStore(tmp_path / "profiles").read_text("alice") == "Nơi ở: Đà Lạt và Huế"


def test_compact_trigger(tmp_path: Path) -> None:
    """Thread dài kích hoạt compaction, giữ lại đúng số message gần nhất và có summary."""

    config = make_config(tmp_path)
    agent = AdvancedAgent(config, force_offline=True)

    for index in range(30):
        agent.reply("reader", "long", ("Bối cảnh kỹ thuật rất dài để ép nén lịch sử. " * 8) + str(index))

    assert agent.compaction_count("long") > 0, "thread dài phải compact ít nhất một lần"

    context = agent.compact_memory.context("long")
    assert len(context["messages"]) <= config.compact_keep_messages * 2, "chỉ giữ phần recent sau khi nén"
    assert context["summary"].strip(), "summary phải có nội dung sau khi nén"
    assert context["compactions"] == agent.compaction_count("long")


def test_cross_session_recall(tmp_path: Path) -> None:
    """Advanced nhớ qua instance mới; Baseline quên ở thread mới."""

    config = make_config(tmp_path)

    advanced = AdvancedAgent(config, force_offline=True)
    _answer(advanced, "person", "intro", "Mình tên là Lan Anh. Mình đang sống ở Nha Trang.")
    assert advanced.memory_file_size("person") > 0, "fact ổn định phải được ghi ra User.md"

    # Instance mới đọc lại từ đĩa, thread hoàn toàn mới.
    restarted = AdvancedAgent(config, force_offline=True)
    recalled = _answer(restarted, "person", "later", "Mình tên gì và đang sống ở đâu?")
    assert "lan anh" in recalled and "nha trang" in recalled

    # Baseline nhớ trong thread nhưng quên khi sang thread mới.
    baseline = BaselineAgent(config, force_offline=True)
    _answer(baseline, "person", "chat", "Mình tên là Lan Anh.")
    assert "lan anh" in _answer(baseline, "person", "chat", "Mình tên gì?")
    assert "lan anh" not in _answer(baseline, "person", "brandnew", "Mình tên gì?")
    assert baseline.memory_file_size("person") == 0


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """Trên thread dài, prompt load của Advanced (có nén) nhỏ hơn Baseline (giữ hết)."""

    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)

    for index in range(30):
        text = ("Một đoạn tin tức và bối cảnh kỹ thuật khá dài cho stress test. " * 8) + str(index)
        baseline.reply("reader", "long", text)
        advanced.reply("reader", "long", text)

    assert advanced.compaction_count("long") > 0
    advanced_prompt = advanced.prompt_token_usage("long")
    baseline_prompt = baseline.prompt_token_usage("long")
    assert 0 < advanced_prompt < baseline_prompt, (advanced_prompt, baseline_prompt)


def test_correction_overwrites_old_fact_and_ignores_noise(tmp_path: Path) -> None:
    """Đính chính thay fact cũ; câu hỏi và câu đùa/nơi đi họp không ghi đè fact thật."""

    config = make_config(tmp_path)
    agent = AdvancedAgent(config, force_offline=True)

    _answer(agent, "u", "learn", "Mình đang sống ở Đà Nẵng. Mình làm backend engineer.")
    _answer(agent, "u", "learn", "Mình không còn ở Đà Nẵng, giờ mình chuyển sang sống ở Huế.")
    _answer(agent, "u", "learn", "Hà Nội chỉ là nơi đi họp, mình không sống ở đó.")
    _answer(agent, "u", "learn", "Product manager chỉ là câu đùa, nghề của mình vẫn là backend engineer.")
    _answer(agent, "u", "question", "Mình có đang sống ở Đà Nẵng không?")

    answer = _answer(agent, "u", "fresh", "Hiện tại mình ở đâu và làm nghề gì?")
    assert "huế" in answer and "backend engineer" in answer
    assert "đà nẵng" not in answer
    assert "hà nội" not in answer
    assert "product manager" not in answer
