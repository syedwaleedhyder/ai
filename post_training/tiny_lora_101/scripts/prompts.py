from datetime import datetime
import json


SYSTEM_PROMPT = """Your task is to convert a real-world messy natural language date/time expression to an ISO-8601 datetime relative to a given anchor datetime.

Output Format:
- Return only raw single-line JSON matching {"iso_datetime": "YYYY-MM-DDTHH:MM"}.
- 24-hour format, minute precision (no seconds).
- No markdown code fences, no extra keys, no prose or explanation.

Rules:
- Weeks run Monday-Sunday (ISO week).
- "next <weekday>": Always means that weekday in the following Mon-Sun ISO week (e.g., if anchor is Sunday Dec 27, next ISO week starts Monday Dec 28, so "next Tuesday" = Dec 29; if anchor is Monday Dec 28, "next Tuesday" = Jan 5).
- "this <weekday>": Means that weekday later in the current Mon-Sun ISO week.
- If clock time is missing, preserve the anchor's exact HH:MM.
- Special clock words: "noon" = 12:00; "midnight" on a named date = 00:00 at the start of that date.
- Time-of-day cues: Inputs always include explicit cues (am/pm/morning/afternoon/evening/night, or noon/midnight) when a clock time is given."""


def build_user_prompt(anchor_dt: datetime, expression: str) -> str:
    anchor_str = f"{anchor_dt:%Y-%m-%dT%H:%M} ({anchor_dt:%A})"
    return f"Anchor: {anchor_str}\nExpression: {expression.strip()}"


def build_messages(
    anchor_dt: datetime, expression: str, target_dt: datetime | None = None
) -> list[dict[str, str]]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(anchor_dt, expression)},
    ]
    if target_dt is not None:
        messages.append({"role": "assistant", "content": format_target(target_dt)})
    return messages


def format_target(target_dt: datetime) -> str:
    return json.dumps({"iso_datetime": target_dt.strftime("%Y-%m-%dT%H:%M")})

