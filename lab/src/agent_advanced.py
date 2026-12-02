from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    estimate_tokens,
    extract_profile_updates,
    merge_profile,
    parse_profile,
    render_profile_reply,
    serialize_profile,
)
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B — ba lớp nhớ: within-session, `User.md` bền vững, và compact memory.

    Khác Baseline ở chỗ fact ổn định được ghi ra file hồ sơ riêng từng user, nên agent
    nhớ lại được qua thread mới và cả qua lần tạo instance mới.
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        # Phần bắt buộc chạy offline xác định; live mode là bonus riêng.
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return self.compact_memory.compaction_count(thread_id)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        # 1. Trích fact ổn định và 2. cập nhật hồ sơ bền vững (chỉ ghi khi thật sự có fact mới).
        updates = extract_profile_updates(message)
        if updates:
            existing = parse_profile(self.profile_store.read_text(user_id))
            merged = merge_profile(existing, updates)
            if merged != existing:
                self.profile_store.write_text(user_id, serialize_profile(merged))

        # 3. Append message người dùng vào compact memory của thread.
        self.compact_memory.append(thread_id, "user", message)

        # 4. Đo prompt context thực sự dùng ở lượt này (profile + summary + recent).
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens

        # 5. Sinh response từ hồ sơ bền vững và 6. append assistant + cộng counter.
        response = self._offline_response(user_id, thread_id, message)
        self.compact_memory.append(thread_id, "assistant", response)
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0) + estimate_tokens(message) + estimate_tokens(response)
        )

        return {"response": response, "mode": "offline", "prompt_tokens": prompt_tokens}

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Ngữ cảnh mang vào một lượt: hồ sơ bền vững + summary + các message gần nhất.

        Message hiện tại đã nằm trong `recent` (vừa append), nên không cộng lại lần nữa.
        """

        context = self.compact_memory.context(thread_id)
        total = estimate_tokens(self.profile_store.read_text(user_id))
        total += estimate_tokens(str(context["summary"]))
        for message in context["messages"]:
            total += estimate_tokens(message["content"])
        return total

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        profile = parse_profile(self.profile_store.read_text(user_id))
        return render_profile_reply(profile)

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — không dùng trong phần bắt buộc offline."""

        raise NotImplementedError
