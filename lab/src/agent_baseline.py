from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    estimate_tokens,
    extract_profile_updates,
    merge_profile,
    render_profile_reply,
)
from model_provider import build_chat_model


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A — chỉ có within-session memory.

    - Nhớ trong phạm vi một thread (session), không có `User.md` bền vững.
    - Thread mới bắt đầu rỗng nên fact dài hạn bị quên, kể cả khi cùng user id.
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        # Phần bắt buộc chạy offline xác định; live mode là bonus riêng.
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _session_profile(self, session: SessionState) -> dict[str, str]:
        """Hồ sơ tạm, dựng lại từ chính các lượt user trong thread này (không bền vững)."""

        profile: dict[str, str] = {}
        for message in session.messages:
            if message["role"] == "user":
                profile = merge_profile(profile, extract_profile_updates(message["content"]))
        return profile

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        # Prompt xử lý ở lượt này = toàn bộ lịch sử thread (baseline không nén gì cả).
        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)
        session.prompt_tokens_processed += prompt_tokens

        response = render_profile_reply(self._session_profile(session))
        session.messages.append({"role": "assistant", "content": response})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)

        return {"response": response, "mode": "offline", "prompt_tokens": prompt_tokens}

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — không dùng trong phần bắt buộc offline."""

        raise NotImplementedError
