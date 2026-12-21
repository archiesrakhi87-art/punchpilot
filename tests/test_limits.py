"""Rate and cost limits: requests per minute per user, and the daily cap that turns the demo read-only."""
from datetime import datetime, timedelta, timezone

from punchpilot.limits import UsageLimits


class Clock:
    def __init__(self):
        self.now = datetime(2026, 11, 2, 9, 0, tzinfo=timezone.utc)

    def __call__(self):
        return self.now

    def tick(self, **kw):
        self.now += timedelta(**kw)


def limits(clock, per_minute=3, daily_cap=100, path=":memory:"):
    return UsageLimits(path, per_minute=per_minute, daily_cap=daily_cap, clock=clock)


def test_requests_past_the_per_minute_limit_are_refused():
    clock = Clock()
    lim = limits(clock)
    assert [lim.admit("M001").allowed for _ in range(4)] == [True, True, True, False]
    assert "3 requests in the last minute" in lim.admit("M001").reason


def test_each_user_has_their_own_limit():
    clock = Clock()
    lim = limits(clock, per_minute=1)
    assert lim.admit("M001").allowed and lim.admit("M002").allowed
    assert not lim.admit("M001").allowed


def test_the_window_moves_on():
    clock = Clock()
    lim = limits(clock, per_minute=1)
    assert lim.admit("u").allowed and not lim.admit("u").allowed
    clock.tick(seconds=61)
    assert lim.admit("u").allowed


def test_past_the_daily_cap_runs_are_read_only_until_the_next_day():
    clock = Clock()
    lim = limits(clock, per_minute=100, daily_cap=2)
    first, second, third = (lim.admit(f"user{i}") for i in range(3))
    assert not first.read_only and not second.read_only
    assert third.allowed and third.read_only and "daily cap of 2" in third.reason
    clock.tick(days=1)
    assert not lim.admit("user0").read_only


def test_counts_survive_between_runs(tmp_path):
    clock = Clock()
    path = tmp_path / "usage.db"
    limits(clock, per_minute=1, path=path).admit("cli")
    assert not limits(clock, per_minute=1, path=path).admit("cli").allowed


def test_refused_requests_are_not_counted():
    clock = Clock()
    lim = limits(clock, per_minute=1)
    lim.admit("u")
    for _ in range(5):
        lim.admit("u")  # refused
    clock.tick(seconds=61)
    assert lim.admit("u").allowed
