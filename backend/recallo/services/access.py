"""What each student may do: their plan, their own limits, and whether the account is suspended."""
import logging
import time
from dataclasses import dataclass

from postgrest.exceptions import APIError

from ..errors import ApiError

log = logging.getLogger(__name__)
SUSPENDED = "Your account is suspended. Contact the Recallo team if you think this is a mistake."


@dataclass(frozen=True)
class Account:
    plan: str = "free"
    daily_limit: int | None = None
    monthly_limit: int | None = None
    disabled_features: tuple = ()
    suspended: bool = False

    def limits(self, rules) -> tuple:
        """(AI actions a day, AI actions a month or None)."""
        premium = self.plan == "premium"
        daily = rules.premium_daily if premium else rules.free_daily
        monthly = rules.premium_monthly if premium else rules.free_monthly
        return (daily if self.daily_limit is None else self.daily_limit,
                monthly if self.monthly_limit is None else self.monthly_limit)


class Accounts:
    SECONDS = 15

    def __init__(self, db):
        self.db = db
        self._cache = {}

    def get(self, user_id: str) -> Account:
        hit = self._cache.get(user_id)
        if hit and hit[1] > time.monotonic():
            return hit[0]
        try:
            rows = self.db.table("student_accounts") \
                .select("plan, daily_limit, monthly_limit, disabled_features, suspended") \
                .eq("user_id", user_id).execute().data
        except APIError as error:
            if error.code != "PGRST205":  # the admin tables have not been added to this database yet
                raise
            log.warning("The admin tables are missing. Run the latest database migration.")
            rows = []
        account = Account(**{**rows[0], "disabled_features": tuple(rows[0]["disabled_features"])}) if rows else Account()
        if len(self._cache) > 1000:
            self._cache.clear()
        self._cache[user_id] = (account, time.monotonic() + self.SECONDS)
        return account

    def active(self, user_id: str) -> Account:
        account = self.get(user_id)
        if account.suspended:
            raise ApiError(SUSPENDED, 403)
        return account

    def forget(self, user_id: str) -> None:
        self._cache.pop(user_id, None)
