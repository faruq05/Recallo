"""Daily AI allowances, so one visitor cannot use up the free quota."""
from flask import request

from ..errors import ApiError
from ..web import services


def use_ai(user=None, cost: int = 1) -> None:
    app = services()
    settings = app.settings
    if user:
        subject, limit = f"user:{user.id}", settings.daily_limit_user
    else:
        subject, limit = f"ip:{request.remote_addr}", settings.daily_limit_anonymous
    for name, allowed in ((subject, limit), ("total", settings.daily_limit_total)):
        granted = app.db.rpc("consume_ai_quota", {"p_subject": name, "p_cost": cost, "p_limit": allowed}).execute()
        if not granted.data:
            message = "You have reached today's limit." if name != "total" else "Recallo has reached today's limit."
            if not user and name != "total":
                message += " Sign in for a higher one."
            raise ApiError(message + " Please try again tomorrow.", 429)
