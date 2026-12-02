from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

# Field tích luỹ (union) thay vì ghi đè: sở thích và style được bồi dần qua nhiều lượt,
# còn các field còn lại (tên, nơi ở, nghề...) luôn lấy giá trị mới nhất để xử lý correction.
ADDITIVE_FIELDS = {"interests", "response_style"}

_KEY_BY_LABEL = {label: key for key, label in PROFILE_FIELDS.items()}

# Vốn từ nhỏ cho offline extraction. Đây là mô phỏng xác định, không phải NLP đầy đủ:
# chủ đích là tách fact ổn định khỏi câu hỏi và nhiễu một cách lặp lại được.
KNOWN_PROFESSIONS = {
    "backend engineer": "backend engineer",
    "mlops engineer": "MLOps engineer",
    "frontend engineer": "frontend engineer",
    "data engineer": "data engineer",
    "ml engineer": "ML engineer",
    "devops engineer": "DevOps engineer",
    "product manager": "product manager",
    "software engineer": "software engineer",
    "fullstack engineer": "fullstack engineer",
}
# Xếp cụm cụ thể trước cụm chung để "cà phê sữa đá" không bị "cà phê" nuốt mất.
KNOWN_DRINKS = ("cà phê sữa đá", "trà sữa", "trà đào", "nước ép", "cà phê", "trà")
KNOWN_FOODS = ("mì quảng", "bún bò", "bún chả", "cơm tấm", "phở")
KNOWN_PETS = ("corgi", "husky", "poodle", "mèo", "chó")

_NEGATION = ("không", "đừng", "chứ")
_JOKE = ("câu đùa", "đùa")
_LOCATION_CUES = ("ở", "sống", "sang")
_PROFESSION_CUES = ("làm", "là", "sang", "nghề")


def estimate_tokens(text: str) -> int:
    """Ước lượng token theo số ký tự (xấp xỉ 4 ký tự/token).

    - Chuỗi rỗng / chỉ khoảng trắng -> 0.
    - Chuỗi có nội dung -> số nguyên dương, xác định và lặp lại được.
    Dùng chung cho cả hai agent để hai cột token so sánh được với nhau.
    """

    stripped = (text or "").strip()
    if not stripped:
        return 0
    return max(1, (len(stripped) + 3) // 4)


@dataclass
class UserProfileStore:
    """Lưu trữ bền vững `User.md`, mỗi user một file riêng dưới `root_dir`."""

    root_dir: Path

    def __post_init__(self) -> None:
        self.root_dir = Path(self.root_dir)

    def path_for(self, user_id: str) -> Path:
        """Chuẩn hoá user id thành slug an toàn, không cho thoát khỏi `root_dir`."""

        slug = re.sub(r"[^0-9A-Za-z_-]+", "_", normalize_text(user_id)).strip("_")
        if not slug:
            raise ValueError(f"User id không hợp lệ: {user_id!r}")
        return self.root_dir / slug / "User.md"

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if path.exists():
            return path.read_text(encoding="utf-8")
        return ""

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        text = self.read_text(user_id)
        if not search_text or search_text not in text:
            return False
        self.write_text(user_id, text.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0


def _clauses(sentence: str) -> list[str]:
    """Tách câu thành mệnh đề theo dấu phẩy / chấm phẩy để cô lập đính chính và nhiễu."""

    return [normalize_text(part) for part in re.split(r"[,;]", sentence) if part.strip()]


def _extract_location(clause_lower: str, clause: str) -> str | None:
    """Trả về địa danh được khẳng định là nơi ở trong một mệnh đề, nếu có."""

    chosen = None
    for name, pos in find_known_locations(clause):
        prefix = clause_lower[max(0, pos - 15):pos]
        if any(neg in prefix for neg in _NEGATION):
            continue
        if not any(cue in prefix for cue in _LOCATION_CUES):
            continue
        chosen = name  # mệnh đề có thể chứa nhiều nơi; lấy nơi được khẳng định sau cùng
    return chosen


def _extract_profession(clause_lower: str) -> str | None:
    best_prof, best_pos = None, -1
    for key, canonical in KNOWN_PROFESSIONS.items():
        start = 0
        while True:
            idx = clause_lower.find(key, start)
            if idx < 0:
                break
            prefix = clause_lower[max(0, idx - 18):idx]
            if not any(neg in prefix for neg in _NEGATION) and any(cue in prefix for cue in _PROFESSION_CUES):
                if idx > best_pos:
                    best_prof, best_pos = canonical, idx
            start = idx + 1
    return best_prof


def extract_profile_updates(message: str) -> dict[str, str]:
    """Chuyển câu khẳng định thành fact hồ sơ ổn định (dict chuỗi -> chuỗi).

    Quy tắc:
    1. Bỏ qua câu hỏi (chứa dấu `?`).
    2. Tách mệnh đề để xử lý đính chính ("không còn ... ở Đà Nẵng, giờ ... ở Huế")
       và nhiễu ("Hà Nội chỉ là nơi đi họp", "product manager chỉ là câu đùa").
    3. Chỉ trả về fact có mặt rõ ràng trong message.

    Các field tích luỹ (interests, response_style) trả về token của riêng message này;
    việc gộp với hồ sơ cũ do agent đảm nhận qua `merge_profile`.
    """

    updates: dict[str, str] = {}
    interests: list[str] = []
    style: list[str] = []

    for sentence in split_sentences(message):
        if "?" in sentence:
            continue

        # Fact đơn trị (tên, nơi ở, nghề, đồ uống, món ăn, thú cưng) xét theo từng mệnh đề
        # để cô lập đính chính và nhiễu nằm trong cùng một câu.
        for clause in _clauses(sentence):
            low = clause.lower()
            joke = any(j in low for j in _JOKE)

            match = re.search(r"tên\s*(?:mình|của mình)?\s*là\s+(.+)", clause, re.IGNORECASE)
            if match:
                name = match.group(1).strip(" .!-")
                if name:
                    updates["name"] = name

            location = _extract_location(low, clause)
            if location:
                updates["location"] = location

            if not joke:
                profession = _extract_profession(low)
                if profession:
                    updates["profession"] = profession

            if any(cue in low for cue in ("đồ uống", "uống", "thích")):
                for drink in KNOWN_DRINKS:
                    if drink in low:
                        updates["favorite_drink"] = drink
                        break

            if any(cue in low for cue in ("món ăn", "ăn", "ruột")):
                for food in KNOWN_FOODS:
                    if food in low:
                        updates["favorite_food"] = food.replace("mì quảng", "mì Quảng")
                        break

            if "nuôi" in low:
                pet_match = re.search(r"(corgi|husky|poodle|mèo|chó)(?:\s+tên\s+(\w+))?", clause, re.IGNORECASE)
                if pet_match:
                    pet = pet_match.group(1).lower()
                    updates["pet"] = f"{pet} tên {pet_match.group(2)}" if pet_match.group(2) else pet

        # Field dạng danh sách (style, interests) xét ở mức câu: các mục thường nằm rải
        # qua nhiều mệnh đề ("Mình thích Python, AI ứng dụng và ...") nên cue chỉ xuất hiện một lần.
        sentence_text = normalize_text(sentence)
        low = sentence_text.lower()
        if any(cue in low for cue in ("trả lời", "câu trả lời", "style", "giải thích", "bullet")):
            if "ngắn gọn" in low or " gọn" in low:
                style.append("ngắn gọn")
            bullet = re.search(r"(\d+)\s*bullet", low)
            if bullet:
                style.append(f"{bullet.group(1)} bullet")
            elif "bullet" in low:
                style.append("bullet")
            if "ví dụ thực chiến" in low:
                style.append("ví dụ thực chiến")
            elif "ví dụ thực tế" in low:
                style.append("ví dụ thực tế")
            elif "ví dụ" in low:
                style.append("ví dụ thực tế")
            if "trade-off" in low or "trade off" in low:
                style.append("trade-off")

        if any(cue in low for cue in ("thích", "quan tâm", "mối quan tâm")):
            if re.search(r"\bpython\b", low):
                interests.append("Python")
            if re.search(r"\bAI\b", sentence_text):
                interests.append("AI")
            if re.search(r"\brag\b", low):
                interests.append("RAG")
            if "mlops" in low:
                interests.append("MLOps")

    style = list(dict.fromkeys(style))
    interests = list(dict.fromkeys(interests))
    if style:
        updates["response_style"] = ", ".join(style)
    if interests:
        updates["interests"] = ", ".join(interests)
    return updates


def merge_profile(existing: dict[str, str], updates: dict[str, str]) -> dict[str, str]:
    """Gộp fact mới vào hồ sơ: union cho field tích luỹ, ghi đè cho phần còn lại."""

    merged = dict(existing)
    for key, value in updates.items():
        if not value:
            continue
        if key in ADDITIVE_FIELDS and merged.get(key):
            current = [tok.strip() for tok in merged[key].split(",") if tok.strip()]
            for tok in [t.strip() for t in value.split(",") if t.strip()]:
                if tok not in current:
                    current.append(tok)
            merged[key] = ", ".join(current)
        else:
            merged[key] = value
    return merged


def serialize_profile(profile: dict[str, str]) -> str:
    """Ghi hồ sơ thành markdown `User.md`."""

    lines = ["# Hồ sơ người dùng", ""]
    for key, label in PROFILE_FIELDS.items():
        if profile.get(key):
            lines.append(f"- {label}: {profile[key]}")
    return "\n".join(lines) + "\n"


def parse_profile(text: str) -> dict[str, str]:
    """Đọc ngược markdown `User.md` thành dict field -> giá trị."""

    profile: dict[str, str] = {}
    for raw in (text or "").splitlines():
        line = raw.strip()
        if line.startswith("- ") and ": " in line:
            label, value = line[2:].split(": ", 1)
            key = _KEY_BY_LABEL.get(label.strip())
            if key and value.strip():
                profile[key] = value.strip()
    return profile


def render_profile_reply(profile: dict[str, str]) -> str:
    """Trả lời xác định dựa trên hồ sơ đã lưu, liệt kê đúng các fact hiện hành."""

    parts = [f"{label}: {profile[key]}" for key, label in PROFILE_FIELDS.items() if profile.get(key)]
    if not parts:
        return "Mình chưa ghi nhớ thông tin ổn định nào về bạn."
    return "Theo hồ sơ đã lưu, mình nhớ về bạn — " + "; ".join(parts) + "."


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Nén các message cũ thành tóm tắt ngắn: giữ câu đầu mỗi message làm fact chính.

    Mục tiêu là *ngắn hơn* phần lịch sử bị thay thế nhưng vẫn giữ các fact cốt lõi
    (ví dụ tên người dùng nói từ sớm), nhờ đó compact giảm được prompt mà không mất recall.
    """

    parts: list[str] = []
    for message in messages:
        content = message["content"] if isinstance(message, dict) else str(message)
        sentences = split_sentences(content)
        snippet = sentences[0] if sentences else normalize_text(content)
        if len(snippet) > 120:
            snippet = snippet[:120].rstrip() + "…"
        parts.append(snippet)
    return " | ".join(parts)


@dataclass
class CompactMemoryManager:
    """Compact memory cho thread dài: giữ nguyên message gần nhất, nén phần cũ vào summary."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {"messages": [], "summary": "", "compactions": 0}
        return self.state[thread_id]

    def _context_tokens(self, thread: dict[str, object]) -> int:
        total = estimate_tokens(str(thread["summary"]))
        for message in thread["messages"]:  # type: ignore[union-attr]
            total += estimate_tokens(message["content"])
        return total

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._thread(thread_id)
        messages = thread["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})

        # Nén khi vượt ngưỡng và còn message cũ để chuyển đi (giữ lại `keep_messages` gần nhất).
        if self._context_tokens(thread) > self.threshold_tokens and len(messages) > self.keep_messages:
            keep = max(0, self.keep_messages)
            older = messages[:-keep] if keep else list(messages)
            recent = messages[-keep:] if keep else []
            new_summary = summarize_messages(older)
            previous = str(thread["summary"]).strip()
            thread["summary"] = f"{previous}\n{new_summary}".strip() if previous else new_summary
            thread["messages"] = recent
            thread["compactions"] = int(thread["compactions"]) + 1

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self._thread(thread_id)
        return {
            "messages": list(thread["messages"]),  # type: ignore[arg-type]
            "summary": str(thread["summary"]),
            "compactions": int(thread["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        return int(self._thread(thread_id)["compactions"])
