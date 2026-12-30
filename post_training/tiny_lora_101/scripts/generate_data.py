"""Generate deterministic, leakage-free train/valid/test JSONL splits."""

from datetime import date, datetime, timedelta
import json
from pathlib import Path
import random

from prompts import build_messages

SEED = 42
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

# (split_name, rows_per_category, start_date, end_date, is_test)
SPLITS = [
    ("train", 40, date(2024, 1, 1), date(2025, 12, 31), False),  # 200 rows
    ("valid", 6, date(2026, 1, 1), date(2026, 6, 30), False),    #  30 rows
    ("test", 10, date(2026, 7, 1), date(2027, 12, 31), True),    #  50 rows
]

WRAPPERS = {
    False: [
        ("train:wrap_sync", "Hey, can we move our sync to {expr}?"),
        ("train:wrap_call", "Let's schedule the call for {expr}."),
        ("train:wrap_book", "Please book it for {expr}, thanks!"),
        ("train:wrap_meet", "Can we meet {expr}?"),
    ],
    True: [
        ("test:wrap_pencil", "Pencil me in for {expr} if you're free."),
        ("test:wrap_review", "Any chance we could push the review to {expr}?"),
        ("test:wrap_lock", "Go ahead and lock in {expr} on my calendar."),
        ("test:wrap_checkin", "Drop a quick check-in invite for {expr}."),
    ],
}


# --- Helpers ---

def sample_anchor(rng: random.Random, start_d: date, end_d: date, forbid_sunday: bool = False) -> datetime:
    while True:
        d = start_d + timedelta(days=rng.randint(0, (end_d - start_d).days))
        if not (forbid_sunday and d.weekday() == 6):
            return datetime(d.year, d.month, d.day, rng.randint(6, 22), rng.choice([0, 15, 30, 45]))


def sample_time(rng: random.Random, is_test: bool) -> tuple[int, int, str, str]:
    """Return (hour_24, minute, phrase, template_id) with zero AM/PM ambiguity."""
    tag = "test" if is_test else "train"
    kind = rng.choice(["exact", "half", "quarter_to", "noon", "midnight"])
    if kind == "noon":
        return 12, 0, ("12 noon" if is_test else "noon"), f"{tag}:time_noon"
    if kind == "midnight":
        return 0, 0, ("midnight sharp" if is_test else "midnight"), f"{tag}:time_midnight"

    # Non-boundary hours so subtracting 15 min stays cleanly inside the same period.
    h24, cue = rng.choice([
        (rng.randint(7, 11), "in the morning"),
        (rng.randint(14, 17), "in the afternoon"),
        (rng.randint(19, 21), "in the evening"),
        (rng.randint(22, 23), "at night"),
    ])
    h12 = h24 if h24 <= 12 else h24 - 12
    if rng.random() < 0.45:
        cue = "am" if h24 < 12 else "pm"

    if kind == "exact":
        return h24, 0, (f"{h12}:00 {cue}" if is_test else f"{h12} {cue}"), f"{tag}:time_exact"
    if kind == "half":
        return h24, 30, (f"thirty past {h12} {cue}" if is_test else f"half past {h12} {cue}"), f"{tag}:time_half"

    dt = datetime(2000, 1, 1, h24, 0) - timedelta(minutes=15)
    phrase = f"15 minutes before {h12} {cue}" if is_test else f"quarter to {h12} {cue}"
    return dt.hour, dt.minute, phrase, f"{tag}:time_qto"


# --- 5 Category Generators ---

def gen_relative_offset(rng: random.Random, anchor: datetime, is_test: bool):
    unit = rng.choice(["minutes", "hours", "days", "weeks"])
    n = rng.choice([15, 30, 45, 75]) if unit == "minutes" else rng.randint(2, 3 if unit == "weeks" else 6)
    phrase = f"{n} {unit} from now" if is_test else f"in {n} {unit}"
    return phrase, anchor + timedelta(**{unit: n}), f"{'test' if is_test else 'train'}:rel_{unit}"


def gen_day_and_time(rng: random.Random, anchor: datetime, is_test: bool):
    days = rng.choice([1, 2, rng.randint(3, 7)])
    day_phrase = (
        "tomorrow" if days == 1 else
        ("two days from today" if is_test else "day after tomorrow") if days == 2 else
        (f"{days} days from now" if is_test else f"in {days} days")
    )
    h24, mm, t_phrase, t_tid = sample_time(rng, is_test)
    d = anchor.date() + timedelta(days=days)
    conn = " around " if is_test else " at "
    return f"{day_phrase}{conn}{t_phrase}", datetime(d.year, d.month, d.day, h24, mm), f"{'test' if is_test else 'train'}:day+{t_tid}"


def gen_weekday(rng: random.Random, anchor: datetime, is_test: bool, mode: str):
    """Handle both 'next <weekday>' (following Mon-Sun ISO week) and 'this <weekday>'."""
    tag = "test" if is_test else "train"
    if mode == "next":
        wd = rng.randint(0, 6)
        d = anchor.date() - timedelta(days=anchor.weekday()) + timedelta(days=7 + wd)
    else:  # 'this': caller guarantees anchor is not Sunday (weekday < 6)
        wd = rng.randint(anchor.weekday() + 1, 6)
        d = anchor.date() + timedelta(days=wd - anchor.weekday())

    if rng.random() < 0.35:  # no clock time -> preserve anchor HH:MM
        return f"{mode} {WEEKDAYS[wd]}", datetime(d.year, d.month, d.day, anchor.hour, anchor.minute), f"{tag}:{mode}_wd_bare"

    h24, mm, t_phrase, t_tid = sample_time(rng, is_test)
    conn = ", " if is_test else " at "
    return f"{mode} {WEEKDAYS[wd]}{conn}{t_phrase}", datetime(d.year, d.month, d.day, h24, mm), f"{tag}:{mode}_wd+{t_tid}"


def gen_noisy_wrapper(rng: random.Random, anchor: datetime, is_test: bool):
    choices = [
        lambda: gen_relative_offset(rng, anchor, is_test),
        lambda: gen_day_and_time(rng, anchor, is_test),
        lambda: gen_weekday(rng, anchor, is_test, "next"),
    ]
    if anchor.weekday() < 6:
        choices.append(lambda: gen_weekday(rng, anchor, is_test, "this"))
    expr, target, inner_tid = rng.choice(choices)()
    wrap_tid, shell = rng.choice(WRAPPERS[is_test])
    return shell.format(expr=expr), target, f"{wrap_tid}+{inner_tid}"


GENERATORS = {
    "relative_offset": gen_relative_offset,
    "relative_day_colloquial_time": gen_day_and_time,
    "next_weekday": lambda rng, a, t: gen_weekday(rng, a, t, "next"),
    "this_weekday": lambda rng, a, t: gen_weekday(rng, a, t, "this"),
    "noisy_wrapper": gen_noisy_wrapper,
}


# --- Build & Verify ---

def main() -> None:
    rng = random.Random(SEED)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    seen_pairs, train_tids, test_tids, split_dates = set(), set(), set(), {}

    for name, per_cat, start_d, end_d, is_test in SPLITS:
        rows, dates = [], []
        for cat, gen_fn in GENERATORS.items():
            made = 0
            while made < per_cat:
                anchor = sample_anchor(rng, start_d, end_d, forbid_sunday=(cat == "this_weekday"))
                expr, target, tid = gen_fn(rng, anchor, is_test)
                a_iso, e_iso = anchor.strftime("%Y-%m-%dT%H:%M"), target.strftime("%Y-%m-%dT%H:%M")
                if (a_iso, expr) in seen_pairs:
                    continue
                seen_pairs.add((a_iso, expr))

                msgs = build_messages(anchor, expr, target)
                assert json.loads(msgs[-1]["content"]) == {"iso_datetime": e_iso}
                dates.append(anchor.date())
                (test_tids if is_test else train_tids).update(tid.split("+"))

                rows.append({
                    "messages": msgs,
                    "meta": {
                        "split": name, "category": cat, "template_id": tid,
                        "anchor_datetime": a_iso, "anchor_weekday": WEEKDAYS[anchor.weekday()],
                        "expression": expr, "expected_iso": e_iso,
                    },
                })
                made += 1

        rng.shuffle(rows)
        split_dates[name] = dates
        (DATA_DIR / f"{name}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        print(f"Wrote {len(rows):3d} rows -> data/{name}.jsonl")

    # Anti-leakage firewalls: disjoint dates + disjoint train/test templates
    assert max(split_dates["train"]) < min(split_dates["valid"]) < max(split_dates["valid"]) < min(split_dates["test"])
    assert not (train_tids & test_tids), f"Template leak: {train_tids & test_tids}"
    print("All sanity & anti-leakage checks PASSED.")


if __name__ == "__main__":
    main()
