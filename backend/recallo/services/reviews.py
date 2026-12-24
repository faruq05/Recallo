"""Spaced repetition, based on the SM-2 algorithm."""
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

# A score out of 10 passes at 8 or more. This one rule is used everywhere.
PASS_SCORE = 8
MIN_EASE = 1.3
MAX_INTERVAL = 180


@dataclass(frozen=True)
class Schedule:
    repetitions: int
    ease: float
    interval_days: int
    next_review_date: date
    mastered: bool


def today() -> date:
    return datetime.now(timezone.utc).date()


def schedule(score: float, repetitions: int = 0, ease: float = 2.5, interval_days: int = 0,
             on: date | None = None) -> Schedule:
    """Plan the next review from an exam score (0 to 10) and the topic's history."""
    on = on or today()
    quality = max(0.0, min(5.0, score / 2))
    ease = max(MIN_EASE, ease + 0.1 - (5 - quality) * (0.08 + (5 - quality) * 0.02))
    passed = score >= PASS_SCORE
    if not passed:
        repetitions, interval = 0, 1
    else:
        repetitions += 1
        if repetitions == 1:
            interval = 1
        elif repetitions == 2:
            interval = 6
        else:
            interval = round(interval_days * ease)
    interval = max(1, min(MAX_INTERVAL, interval))
    return Schedule(repetitions, round(ease, 3), interval, on + timedelta(days=interval), passed)


def flag_overdue(app, user_id: str) -> int:
    """Mark topics whose review date has passed. Past scores are never changed."""
    rows = app.db.table("user_topic_review_features").select("topic_id") \
        .eq("user_id", user_id).lt("next_review_date", today().isoformat()).execute().data
    if rows:
        app.db.table("topics").update({"topic_status": "Weak"}).eq("user_id", user_id) \
            .in_("topic_id", [r["topic_id"] for r in rows]).execute()
    return len(rows)
