"""Writes down every request to a provider, and holds back models that reached a limit set by an admin."""
import logging
import time
from datetime import datetime, timedelta, timezone

from flask import g, has_request_context

log = logging.getLogger(__name__)


def until_midnight() -> float:
    now = datetime.now(timezone.utc)
    return ((now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0) - now).total_seconds()


def _caller():
    """The student this request is for, if any: (user ID, account)."""
    if not has_request_context():
        return None, None
    user = g.get("user")
    return user.id if user else None, g.get("account")


class Meter:
    def __init__(self, db=None):
        self.db = db

    def record(self, feature: str, model, started: float, *, status: str, http: int | None = None,
               tokens_in: int = 0, tokens_out: int = 0, error: str = "", quota: dict | None = None) -> None:
        if self.db is None:
            return
        row = {"user_id": _caller()[0], "feature": feature, "provider": model.provider.slug, "model": model.name,
               "status": status, "http_status": http, "input_tokens": tokens_in, "output_tokens": tokens_out,
               "cost": model.cost(tokens_in, tokens_out), "error": error[:300] or None,
               "latency_ms": round((time.monotonic() - started) * 1000)}
        try:
            self.db.rpc("record_ai_request", {"p_row": row, "p_model_id": model.id or None, "p_quota": quota}).execute()
        except Exception as problem:
            # The student's answer matters more than the statistics.
            log.warning("Could not save AI usage: %s", getattr(problem, "message", type(problem).__name__))

    def load(self) -> dict:
        """Today's and this month's use, by provider."""
        return {row["provider"]: row for row in self.db.rpc("ai_load", {}).execute().data} if self.db else {}

    def allowed(self, catalog, chain: list) -> tuple:
        """(models that may be used now, seconds to wait for each one held back by a limit)."""
        rules = catalog.settings
        _, account = _caller()
        premium = bool(account and account.plan == "premium")
        if rules.paid_models == "off" or (rules.paid_models == "premium" and not premium):
            chain = [m for m in chain if not m.paid]
        capped = rules.daily_spend_cap is not None or rules.monthly_spend_cap is not None
        if not capped and not any(p.requests_per_minute or p.requests_per_day or p.tokens_per_day
                                  for p in {m.provider for m in chain}):
            return chain, []
        try:
            load = self.load()
        except Exception as problem:
            log.warning("Could not read AI usage: %s", getattr(problem, "message", type(problem).__name__))
            return chain, []
        spent = over_budget(rules, load)
        ready, held = [], []
        for model in chain:
            wait = until_midnight() if model.paid and spent else provider_wait(model.provider, load.get(model.provider.slug))
            if wait:
                held.append(wait)
            else:
                ready.append(model)
        return ready, held


def over_budget(rules, load: dict) -> bool:
    day = sum(float(row["day_cost"]) for row in load.values())
    month = sum(float(row["month_cost"]) for row in load.values())
    return (rules.daily_spend_cap is not None and day >= rules.daily_spend_cap) \
        or (rules.monthly_spend_cap is not None and month >= rules.monthly_spend_cap)


def provider_wait(provider, used: dict | None) -> float:
    """Seconds until a provider may be asked again under the limits set for it. 0 means now."""
    if not used:
        return 0
    if (provider.requests_per_day and used["day_requests"] >= provider.requests_per_day) \
            or (provider.tokens_per_day and used["day_tokens"] >= provider.tokens_per_day):
        return until_midnight()
    if provider.requests_per_minute and used["minute_requests"] >= provider.requests_per_minute:
        return 60
    return 0
