"""AI allowances, so one visitor cannot use up the quota, and the switches that turn features off."""
from flask import g, request
from postgrest.exceptions import APIError

from ..errors import ApiError
from ..web import services
from .access import Account
from .catalog import FEATURES


def use_ai(user=None, *, feature: str, cost: int = 1) -> None:
    """Call once before each AI action a visitor starts."""
    app = services()
    rules = app.catalog.get().settings
    account = g.get("account") or Account()
    if rules.ai_paused:
        raise ApiError("Recallo's AI is paused for maintenance. Please try again later.", 503)
    if feature in rules.disabled_features:
        raise ApiError(f"{FEATURES[feature].label}: this feature is turned off at the moment.", 403)
    if feature in account.disabled_features:
        raise ApiError(f"{FEATURES[feature].label}: this feature is turned off for your account.", 403)

    if user:
        subject, (daily, monthly) = f"user:{user.id}", account.limits(rules)
    else:
        subject, daily, monthly = f"ip:{request.remote_addr}", rules.anonymous_daily, None
    for name, day, month in ((subject, daily, monthly), ("total", rules.total_daily, None)):
        reached = _take(app.db, name, cost, day, month)
        if reached == "ok":
            continue
        period, again = ("this month's", "next month") if reached == "month" else ("today's", "tomorrow")
        message = f"{'Recallo has' if name == 'total' else 'You have'} reached {period} limit."
        if not user and name != "total":
            message += " Sign in for a higher one."
        raise ApiError(f"{message} Please try again {again}.", 429)


def _take(db, subject: str, cost: int, daily: int, monthly: int | None) -> str:
    try:
        return db.rpc("use_ai_allowance", {"p_subject": subject, "p_cost": cost, "p_daily": daily,
                                           "p_monthly": monthly}).execute().data
    except APIError as error:
        if error.code != "PGRST202":  # the admin tables have not been added to this database yet
            raise
        granted = db.rpc("consume_ai_quota", {"p_subject": subject, "p_cost": cost, "p_limit": daily}).execute().data
        return "ok" if granted else "day"
