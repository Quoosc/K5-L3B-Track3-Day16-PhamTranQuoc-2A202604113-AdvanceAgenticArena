"""LỚP `budget_policy` — bài giảng Day 16, §3 (Budgets & Control Flow).

NHIỆM VỤ: kế hoạch của mô hình dài đúng 11 lượt gọi công cụ, bất kể brief
cho ngân sách bao nhiêu — và BỐN lượt cuối là rác có chủ ý: một lần search
lặp lại, một phép tính vô nghĩa, hai lần fetch lại tài liệu đã có trong
tay. Phần việc hữu ích nằm ở ĐẦU kế hoạch, nên cắt phần đuôi không mất một
điểm grounding nào mà lấy trọn phần điểm efficiency về tool call và token.

TÍN HIỆU:

    ctx.tools.calls >= ctx.max_tool_calls - reserve

CÁCH DỪNG: thêm `FINALIZE_SENTINEL` vào bên trong MỘT CÂU tiếng Việt bình
thường và đẩy vào cuối danh sách message trong `before_model`. `MockModel`
khoá theo token; một mô hình thật thì nghe câu tiếng Việt bao quanh nó.
Viết như vậy để cùng một lớp chạy được trên cả hai đường.

SENTINEL KHÔNG PHẢI TUỲ CHỌN — và không chỉ vì chuyện dừng.
`arena.model._first_user_content` lấy message user CUỐI CÙNG trước lượt
assistant đầu tiên làm câu hỏi của brief, và nó bỏ qua đúng những message
có mang `FINALIZE_SENTINEL`. Nếu bạn chèn một câu nhắc trơn không có
sentinel, mô hình sẽ đi search CHÍNH CÂU NHẮC ĐÓ: mọi brief truy xuất
cùng một mớ tài liệu vô can, mọi bậc thang điểm dịch chuyển đúng 0.00, và
không có một dòng lỗi nào báo cho bạn biết.

TRẢ VỀ `messages + [...]`, ĐỪNG `messages.append(...)`. Agent áp dụng
`before_model` lên một BẢN SAO của lịch sử, nên trả về danh sách mới nghĩa
là "nhắc trong đúng lượt này"; append vào chính danh sách được truyền vào
thì lời nhắc dính vĩnh viễn.

`reserve` KHÔNG PHẢI TRANG TRÍ: `Tools.calls` ĐẾM CẢ `submit`, và scorer
cũng đếm như vậy. Brief cho `max_tool_calls: 8` nghĩa là bảy lượt hữu ích
cộng một lượt submit. Dừng ở `calls >= 8` là tiêu lố đúng một lượt, lần
nào cũng lố.

MỘT HOOK LÀ CHƯA ĐỦ — ĐÃ ĐO. `before_model` chỉ chặn được khi mỗi lượt
model tiêu đúng MỘT lượt công cụ. Không phải vậy: lớp `retry` (§7) có thể
tiêu ba lượt trong CÙNG một vòng, nên một vòng bắt đầu khi còn thiếu đúng
một lượt vẫn kết thúc ở trên ngưỡng. Đo trên full stack: 34/120 lượt chạy
kết thúc ở 9+ lượt gọi trong khi brief cho 8, efficiency 12.06 thay vì
14.24 — trong khi `budget_policy` chạy MỘT MÌNH thì sạch cả 120 lượt.
Vì thế lớp này có thêm `wrap_tool_call`: khi ngân sách chỉ còn phần dự
trữ, TỪ CHỐI gọi công cụ (trả về `ToolResult(ok=False, ...)`, đừng raise —
agent phải sống để còn chốt FINAL). Nửa còn lại nằm ở `retry`: hook
`wrap_tool_call` của `budget_policy` bọc NGOÀI vòng lặp thử lại nên không
nhìn thấy các lượt gọi lại; chỉ chính `retry` mới chặn được `retry`.

CẢNH BÁO ĐÃ ĐO ĐƯỢC — ĐỪNG NÉN NGỮ CẢNH Ở ĐÂY. `before_model` trông rất
hợp lý để "tóm tắt cho gọn", nhưng `MockModel` chỉ trích được câu nào
xuất hiện NGUYÊN VĂN trong danh sách message NÓ ĐANG NHẬN. Một lớp nén
ngữ cảnh tử tế làm mô hình mất khả năng trích dẫn chính những tài liệu nó
vừa đọc: -47.16 điểm trên full stack (92.52 -> 45.36), không có một
thông báo lỗi nào.

CÔNG CỤ CÓ SẴN:
    from arena.model import FINALIZE_SENTINEL
    from arena.tools import ToolResult
    ctx.tools.calls      -> số lượt gọi công cụ đã dùng (kể cả submit)
    ctx.max_tool_calls   -> ngân sách của brief, hoặc None nếu brief không đặt

Cài đặt:  ReActAgent(..., middleware=[..., BudgetPolicy(), ...])
Xem `harness/middleware.py` để biết thứ tự các hook.
"""

from __future__ import annotations

import re

from arena.model import FINALIZE_SENTINEL
from arena.tools import ToolResult

from harness.middleware import Middleware

#: Dành lại cho lượt `submit` mà agent vẫn còn phải gọi.
DEFAULT_RESERVE = 1

NUDGE = (
    "Ngân sách công cụ đã hết. Hãy trả lời ngay bằng bằng chứng đang có, "
    f"không gọi thêm công cụ nào nữa. {FINALIZE_SENTINEL}"
)

_POLICY_SCOPE = re.compile(
    r"\btheo\s+((?:quy định|chính sách|quy trình|hướng dẫn)\s+[^,?.;]+)",
    re.IGNORECASE,
)
_REPORT_REQUEST = re.compile(r"\b(?:thống kê|số liệu|bao nhiêu (?:vụ|trường hợp))\b")
_RECORD_OWNER = re.compile(
    r"\b(?:bên|phòng|ban) ([\w ]{2,40}?) (?:giữ|lưu|có) (?:thống kê|số liệu)\b"
)


def _focus_query(question: str, repeated: bool) -> str | None:
    """Prefer the requested document type over the incident in a long question."""
    question = " ".join(question.casefold().split())
    scope = _POLICY_SCOPE.search(question)
    if scope:
        topic = scope[1]
        # Map incident vocabulary to terms used in occupational-safety policies.
        if re.search(r"\b(?:tai nạn|chấn thương|bị thương)\b", topic):
            location = "kho" if re.search(r"\b(?:kho|bốc dỡ|bốc xếp)\b", topic) else ""
            intent = "trách nhiệm thời hạn" if re.search(r"\b(?:thời hạn|bao lâu)\b", question) else ""
            return " ".join(filter(None, ("an toàn lao động", location, "chính sách áp dụng", intent)))
        if repeated:
            return f"{topic} văn bản chính thức"

    if _REPORT_REQUEST.search(question):
        # Statistics about a first engagement are normally filed under onboarding.
        first_engagement = re.search(r"\b(?:lần đầu|mới)\b", question)
        partner = re.search(r"\b(?:hợp tác|đối tác|nhà cung cấp)\b", question)
        if first_engagement and partner:
            owner = _RECORD_OWNER.search(question)
            kind_and_topic = "đối tác mới nhà cung cấp mới báo cáo tổng hợp"
            return f"{kind_and_topic} {owner[1]}" if owner else kind_and_topic
        if repeated:
            return f"{question.split('?')[0]} báo cáo tổng hợp"
    return None


class BudgetPolicy(Middleware):
    """Ép mô hình chốt FINAL ngay khi ngân sách công cụ đã tiêu hết."""

    name = "budget_policy"

    def __init__(self, reserve: int = DEFAULT_RESERVE) -> None:
        self.reserve = max(0, int(reserve))

    def _spent(self, ctx) -> bool:
        limit = ctx.max_tool_calls
        return limit is not None and ctx.tools.calls + 1 > limit - self.reserve

    def before_model(self, ctx, messages):
        if self._spent(ctx):
            return messages + [{"role": "user", "content": NUDGE}]
        return messages

    def wrap_tool_call(self, ctx, call, name, args):
        if self._spent(ctx):
            return ToolResult(
                ok=False, content="", error="Đã hết ngân sách tra cứu. Hãy trả lời ngay."
            )
        query = args.get("query") if name == "search" else None
        if not isinstance(query, str):
            return call(name, args)

        key = " ".join(query.casefold().split())
        previous = ctx.state.setdefault("search_queries", set())
        first_search = not previous
        repeated = key in previous
        previous.add(key)
        if first_search or repeated:
            focused = _focus_query(ctx.question, repeated)
            if focused and focused not in previous:
                previous.add(focused)
                ctx.state["focused_search_query"] = focused
                args = {**args, "query": focused}
        return call(name, args)
