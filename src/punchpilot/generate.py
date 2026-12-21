"""Make the synthetic workforce data set, plant known errors, and write an answer key.

Run:  python -m punchpilot.generate            (writes to data/)
      python -m punchpilot.generate --seed 7 --out some/folder --sqlite

Everything here is made up. Names come from the Faker library, emails use
example.com and phone numbers start with +91 00, which no real number does.

How it works:
  1. Make 60 employees at 3 sites, each with a fixed shift pattern.
  2. Make 4 weeks of planned shifts (schedules) and matching clean punches.
     The clean data breaks no rule.
  3. Plant 20 errors of each of the 6 types (120 in all) and write each one
     to the answer key. Each error gets its own person-day or person-week so
     errors never hide one another.
  4. Work out what payroll paid each week (pay_summary), then plant the
     unpaid-overtime errors there.
  5. Make 40 swap requests where the right decision is known by design.

The random numbers come from random.Random(seed), so the same seed always
gives the same errors and swaps.
"""
from __future__ import annotations

import argparse
import csv
import random
import sqlite3
from datetime import date, datetime, time, timedelta
from pathlib import Path

from faker import Faker

from .data import DEFAULT_DATA_DIR

START = date(2026, 11, 2)   # a Monday; the data covers 4 weeks from here
WEEKS = 4
SHIFT_SPAN_MIN = 510         # 8.5 hours from IN to OUT ...
MEAL_MIN = 30                # ... including a 30-minute meal = 8 hours worked
ERRORS_PER_TYPE = 20

LOCATIONS = [
    ("L1", "Riverside Store", "store"),
    ("L2", "Northgate Warehouse", "warehouse"),
    ("L3", "Lakeview Clinic", "clinic"),
]
# (role, skill the role's shifts need) per site
ROLES = {
    "L1": [("cashier", "cashier"), ("stock_associate", "stocking")],
    "L2": [("picker", "picking"), ("forklift_operator", "forklift")],
    "L3": [("nurse", "nursing"), ("front_desk", "front_desk")],
}
EXTRA_SKILLS = {
    "L1": ["cashier", "stocking", "customer_service"],
    "L2": ["picking", "forklift", "packing"],
    "L3": ["nursing", "front_desk", "phlebotomy"],
}
# Two shift patterns per site: name -> start time
TEMPLATES = {
    "L1": {"early": "06:00", "late": "13:30"},
    "L2": {"early": "06:00", "late": "14:00"},
    "L3": {"day": "07:30", "evening": "13:30"},
}
SWAP_NOTES = [
    "Family function that day", "Doctor's appointment", "Exam at college",
    "Travelling out of town", "Child's school event", "Wedding in the family",
]


# ----------------------------------------------------------------- helpers

def at(d: date, hhmm: str) -> datetime:
    return datetime.combine(d, time.fromisoformat(hhmm))


def week_of(d: date) -> date:
    return d - timedelta(days=d.weekday())


def all_dates() -> list[date]:
    return [START + timedelta(days=i) for i in range(WEEKS * 7)]


def punch(ptype: str, ts: datetime, loc: str) -> dict:
    return {"type": ptype, "ts": ts, "loc": loc}


def hm(minutes: int) -> str:
    """650 -> '10h 50m'"""
    return f"{minutes // 60}h {minutes % 60:02d}m"


def find(day: dict, ptype: str) -> dict:
    return next(p for p in day["punches"] if p["type"] == ptype and p["loc"] == day["loc"])


# --------------------------------------------------------------- employees

def make_employees(rng: random.Random, fake: Faker) -> list[dict]:
    employees = []
    n = 1
    for loc, _name, _type in LOCATIONS:
        for i in range(20):
            role, skill = ROLES[loc][i % 2]
            extras = [s for s in EXTRA_SKILLS[loc] if s != skill and rng.random() < 0.35]
            if i < 13:
                etype, limit, days_per_week = "full_time", 48, 5
            else:
                etype = "part_time"
                limit = rng.choice([24, 32])
                days_per_week = 3 if limit == 24 else rng.choice([3, 4])
            first, last = fake.first_name(), fake.last_name()
            employees.append({
                "employee_id": f"E{n:03d}",
                "name": f"{first} {last}",
                "email": f"{first}.{last}.{n:03d}@example.com".lower().replace(" ", ""),
                "phone": f"+91 00{rng.randint(0, 99999999):08d}",
                "home_location_id": loc,
                "role": role,
                "skills": "|".join([skill] + extras),
                "employment_type": etype,
                "weekly_hour_limit": limit,
                "shift_template": rng.choice(list(TEMPLATES[loc])),
                # not written to CSV, used while generating:
                "_skill": skill,
                "_days_per_week": days_per_week,
            })
            n += 1
    return employees


# ------------------------------------------------------ schedules and days

def make_schedules(rng: random.Random, employees: list[dict]) -> list[dict]:
    shifts = []
    n = 1
    for e in employees:
        loc = e["home_location_id"]
        start_hhmm = TEMPLATES[loc][e["shift_template"]]
        for w in range(WEEKS):
            monday = START + timedelta(weeks=w)
            for dow in sorted(rng.sample(range(7), e["_days_per_week"])):
                d = monday + timedelta(days=dow)
                start = at(d, start_hhmm)
                shifts.append({
                    "shift_id": f"S{n:04d}",
                    "employee_id": e["employee_id"],
                    "location_id": loc,
                    "date": d,
                    "start": start,
                    "end": start + timedelta(minutes=SHIFT_SPAN_MIN),
                    "meal_minutes": MEAL_MIN,
                    "required_skill": e["_skill"],
                })
                n += 1
    return shifts


def make_day(rng: random.Random, emp: dict, d: date, extra_min: int = 0) -> dict:
    """One clean worked day: IN, meal, OUT. extra_min = staying late."""
    loc = emp["home_location_id"]
    jitter = timedelta(minutes=rng.randint(-5, 5))  # moves the whole day, so hours stay exact
    t_in = at(d, TEMPLATES[loc][emp["shift_template"]]) + jitter
    meal_start = t_in + timedelta(minutes=rng.choice([210, 225, 240, 255, 270]))
    return {
        "emp": emp["employee_id"], "date": d, "loc": loc,
        "punches": [
            punch("IN", t_in, loc),
            punch("MEAL_START", meal_start, loc),
            punch("MEAL_END", meal_start + timedelta(minutes=MEAL_MIN), loc),
            punch("OUT", t_in + timedelta(minutes=SHIFT_SPAN_MIN + extra_min), loc),
        ],
        "worked_min": SHIFT_SPAN_MIN - MEAL_MIN + extra_min,  # what payroll will pay
    }


def make_days(rng: random.Random, employees: list[dict], shifts: list[dict]) -> dict:
    """Clean punches for every planned shift. Some full-timers stay late (paid overtime)."""
    by_id = {e["employee_id"]: e for e in employees}
    days = {}
    late_count: dict[tuple[str, date], int] = {}
    for s in shifts:
        emp = by_id[s["employee_id"]]
        extra = 0
        wk = (emp["employee_id"], week_of(s["date"]))
        # full-timers stay 1-2 hours late on some days, at most twice a week
        if emp["employment_type"] == "full_time" and late_count.get(wk, 0) < 2 and rng.random() < 0.18:
            extra = rng.choice([60, 120])
            late_count[wk] = late_count.get(wk, 0) + 1
        days[(emp["employee_id"], s["date"])] = make_day(rng, emp, s["date"], extra)
    return days


def shift_day(day: dict, minutes: int) -> None:
    """Move every punch of a day by the same number of minutes."""
    for p in day["punches"]:
        p["ts"] += timedelta(minutes=minutes)


# ---------------------------------------------------------------- planting

class Planter:
    """Keeps track of which person-days and person-weeks already hold an error."""

    def __init__(self, rng, employees, days):
        self.rng = rng
        self.emps = {e["employee_id"]: e for e in employees}
        self.days = days
        self.used_days: set[tuple[str, date]] = set()
        self.used_weeks: set[tuple[str, date]] = set()   # weeks reserved for weekly errors
        self.key: list[dict] = []

    def record(self, etype, emp, d, how):
        self.key.append({
            "error_type": etype, "employee_id": emp,
            "location_id": self.emps[emp]["home_location_id"],
            "date": d.isoformat(), "how_planted": how,
        })

    def free_day(self, k) -> bool:
        return k in self.days and k not in self.used_days and (k[0], week_of(k[1])) not in self.used_weeks

    def week_minutes(self, emp, wk) -> list[int]:
        return [day["worked_min"] for (e, d), day in self.days.items() if e == emp and week_of(d) == wk]

    # -- weekly errors ------------------------------------------------------

    def over_weekly_limit(self):
        """Add an unscheduled extra shift on a day off so the week goes past the limit."""
        candidates = [(e, START + timedelta(weeks=w)) for e in self.emps for w in range(WEEKS)]
        self.rng.shuffle(candidates)
        done = 0
        for emp_id, wk in candidates:
            if done == ERRORS_PER_TYPE:
                break
            emp = self.emps[emp_id]
            days_off = [wk + timedelta(days=i) for i in range(7) if (emp_id, wk + timedelta(days=i)) not in self.days]
            if not days_off:
                continue
            total = sum(self.week_minutes(emp_id, wk))
            limit_min = emp["weekly_hour_limit"] * 60
            worked = max(480, limit_min - total + 60)   # at least 1 hour over the limit
            if worked > 600:
                continue
            d = self.rng.choice(days_off)
            self.days[(emp_id, d)] = make_day(self.rng, emp, d, extra_min=worked - 480)
            self.used_weeks.add((emp_id, wk))
            new_total = total + worked
            self.record("over_weekly_limit", emp_id, wk,
                        f"extra unscheduled {worked / 60:g}h shift on {d}; week total "
                        f"{new_total / 60:g}h vs {emp['weekly_hour_limit']}h limit")
            done += 1
        assert done == ERRORS_PER_TYPE, "not enough weeks for over_weekly_limit"

    def reserve_unpaid_overtime(self) -> list[tuple[str, date]]:
        """Pick weeks that have real overtime; their pay records are changed later."""
        candidates = []
        for e in self.emps:
            for w in range(WEEKS):
                wk = START + timedelta(weeks=w)
                if (e, wk) in self.used_weeks:
                    continue
                ot = sum(max(0, m - 480) for m in self.week_minutes(e, wk))
                if ot >= 60:
                    candidates.append((e, wk))
        self.rng.shuffle(candidates)
        chosen = candidates[:ERRORS_PER_TYPE]
        assert len(chosen) == ERRORS_PER_TYPE, "not enough overtime weeks for unpaid_overtime"
        self.used_weeks.update(chosen)
        return chosen

    # -- daily errors -------------------------------------------------------

    def _pick_days(self):
        keys = sorted(self.days)
        self.rng.shuffle(keys)
        return keys

    def missed_punch(self):
        done = 0
        for k in self._pick_days():
            if done == ERRORS_PER_TYPE:
                break
            if not self.free_day(k):
                continue
            day = self.days[k]
            which = "OUT" if self.rng.random() < 0.7 else "IN"
            p = find(day, which)
            day["punches"].remove(p)
            day["worked_min"] = 480  # payroll falls back to the scheduled 8 hours
            self.used_days.add(k)
            self.record("missed_punch", k[0], k[1], f"removed the {which} punch at {p['ts']:%H:%M}")
            done += 1
        assert done == ERRORS_PER_TYPE

    def overlapping_punches(self):
        done = 0
        for k in self._pick_days():
            if done == ERRORS_PER_TYPE:
                break
            if not self.free_day(k):
                continue
            day = self.days[k]
            other = self.rng.choice([loc for loc, _, _ in LOCATIONS if loc != day["loc"]])
            t_in = find(day, "IN")["ts"]
            start = t_in + timedelta(minutes=self.rng.choice([45, 60, 75, 90]))
            end = start + timedelta(minutes=self.rng.choice([60, 75, 90, 105]))  # ends before the meal
            day["punches"] += [punch("IN", start, other), punch("OUT", end, other)]
            self.used_days.add(k)
            self.record("overlapping_punches", k[0], k[1],
                        f"second clock-in at {other} {start:%H:%M}-{end:%H:%M} during the main shift")
            done += 1
        assert done == ERRORS_PER_TYPE

    def missed_meal_break(self):
        done = 0
        for k in self._pick_days():
            if done == ERRORS_PER_TYPE:
                break
            if not self.free_day(k):
                continue
            day = self.days[k]
            ms, me, out = find(day, "MEAL_START"), find(day, "MEAL_END"), find(day, "OUT")
            t_in = find(day, "IN")["ts"]
            kind = ["no_meal", "short_meal", "late_meal"][done % 3]
            # every variant keeps hours worked the same, so no other rule is touched
            if kind == "no_meal":
                day["punches"].remove(ms)
                day["punches"].remove(me)
                out["ts"] -= timedelta(minutes=30)
                how = "removed the meal break and moved OUT 30 min earlier"
            elif kind == "short_meal":
                me["ts"] = ms["ts"] + timedelta(minutes=15)
                out["ts"] -= timedelta(minutes=15)
                how = "meal break cut to 15 min and OUT moved 15 min earlier"
            else:
                ms["ts"] = t_in + timedelta(minutes=self.rng.choice([330, 345, 360]))
                me["ts"] = ms["ts"] + timedelta(minutes=30)
                how = f"meal break moved to start {(ms['ts'] - t_in).seconds / 3600:g}h after clock-in"
            self.used_days.add(k)
            self.record("missed_meal_break", k[0], k[1], how)
            done += 1
        assert done == ERRORS_PER_TYPE

    def short_rest(self):
        """Pull two shifts on back-to-back days closer together (hours unchanged)."""
        done = 0
        for k in self._pick_days():
            if done == ERRORS_PER_TYPE:
                break
            emp, d2 = k
            k1 = (emp, d2 - timedelta(days=1))
            if not (self.free_day(k) and self.free_day(k1)):
                continue
            day1, day2 = self.days[k1], self.days[k]
            out1, in2 = find(day1, "OUT")["ts"], find(day2, "IN")["ts"]
            gap = int((in2 - out1).total_seconds() // 60)
            target = self.rng.choice([450, 480, 510, 540, 570, 600, 630])  # 7.5 to 10.5 hours
            move = gap - target
            if in2 - timedelta(minutes=move) >= at(d2, "05:00"):
                shift_day(day2, -move)
                how = f"shift on {d2} moved {hm(move)} earlier"
            elif out1 + timedelta(minutes=move) <= at(k1[1], "23:30"):
                shift_day(day1, move)
                how = f"shift on {k1[1]} moved {hm(move)} later"
            else:
                continue
            self.used_days.update([k, k1])
            self.record("short_rest", emp, d2, f"{how}, leaving {hm(target)} rest")
            done += 1
        assert done == ERRORS_PER_TYPE


# ------------------------------------------------------------- pay summary

def make_pay_summary(days: dict) -> dict[tuple[str, date], dict]:
    """What payroll paid: daily overtime past 8h, weekly overtime past 48h of regular time."""
    weeks: dict[tuple[str, date], list[int]] = {}
    for (emp, d), day in days.items():
        weeks.setdefault((emp, week_of(d)), []).append(day["worked_min"])
    pay = {}
    for (emp, wk), mins in sorted(weeks.items()):
        daily_ot = sum(max(0, m - 480) for m in mins)
        weekly_ot = max(0, sum(mins) - daily_ot - 48 * 60)
        ot = daily_ot + weekly_ot
        pay[(emp, wk)] = {"employee_id": emp, "week_start": wk,
                          "regular_min": sum(mins) - ot, "overtime_min": ot}
    return pay


def plant_unpaid_overtime(rng, planter: Planter, pay: dict, weeks: list) -> None:
    for emp, wk in weeks:
        rec = pay[(emp, wk)]
        owed = rec["overtime_min"]
        cut = owed if rng.random() < 0.6 else 60   # pay none, or pay 1 hour short
        rec["overtime_min"] -= cut
        rec["regular_min"] += cut                   # paid at the regular rate instead
        planter.record("unpaid_overtime", emp, wk,
                       f"{owed / 60:g}h overtime worked, {rec['overtime_min'] / 60:g}h paid as overtime")


# ------------------------------------------------------------------- swaps

def make_swaps(rng: random.Random, employees: list[dict], shifts: list[dict]):
    """40 swap requests. The generator picks each taker so exactly one known
    outcome holds: approve, or decline for one named reason."""
    emps = {e["employee_id"]: e for e in employees}
    by_emp: dict[str, dict[date, dict]] = {}
    for s in shifts:
        by_emp.setdefault(s["employee_id"], {})[s["date"]] = s

    def facts(taker_id, shift):
        t = emps[taker_id]
        mine = by_emp.get(taker_id, {})
        wk = week_of(shift["date"])
        week_min = sum(480 for d in mine if week_of(d) == wk)
        rest_ok = True
        before = mine.get(shift["date"] - timedelta(days=1))
        after = mine.get(shift["date"] + timedelta(days=1))
        if before and (shift["start"] - before["end"]) < timedelta(hours=11):
            rest_ok = False
        if after and (after["start"] - shift["end"]) < timedelta(hours=11):
            rest_ok = False
        return {
            "availability": shift["date"] not in mine,
            "skill": shift["required_skill"] in t["skills"].split("|"),
            "weekly_limit": week_min + 480 <= t["weekly_hour_limit"] * 60,
            "rest": rest_ok,
        }

    plan = ["approve"] * 16 + ["availability", "skill", "weekly_limit", "rest"] * 6
    rng.shuffle(plan)
    used_shifts: set[str] = set()
    requests, key = [], []
    why = {
        "approve": "taker is free, skilled, within weekly limit and has enough rest",
        "availability": "taker is already scheduled that day",
        "skill": "taker lacks the skill the shift needs",
        "weekly_limit": "taker would go over their weekly hour limit",
        "rest": "taker would have under 11 hours rest next to the shift",
    }
    for n, outcome in enumerate(plan, start=1):
        for _ in range(5000):
            shift = rng.choice(shifts)
            if shift["shift_id"] in used_shifts:
                continue
            takers = [e for e in emps if e != shift["employee_id"]
                      and emps[e]["home_location_id"] == shift["location_id"]]
            rng.shuffle(takers)
            want = {c: True for c in ("availability", "skill", "weekly_limit", "rest")}
            if outcome != "approve":
                want[outcome] = False
            match = next((t for t in takers if facts(t, shift) == want), None)
            if match:
                break
        else:
            raise RuntimeError(f"could not build a swap case for {outcome}")
        used_shifts.add(shift["shift_id"])
        rid = f"R{n:03d}"
        requests.append({
            "request_id": rid, "shift_id": shift["shift_id"],
            "requester_id": shift["employee_id"], "taker_id": match,
            "requested_at": (shift["start"] - timedelta(days=rng.randint(2, 6), hours=rng.randint(0, 8))).isoformat(timespec="minutes"),
            "note": rng.choice(SWAP_NOTES), "status": "pending",
        })
        key.append({
            "request_id": rid,
            "expected_decision": "approve" if outcome == "approve" else "decline",
            "expected_failed_check": "" if outcome == "approve" else outcome,
            "why": why[outcome],
        })
    return requests, key


# ------------------------------------------------------------------ output

def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (v.isoformat() if isinstance(v, (date, datetime)) else v) for k, v in r.items()})


def generate(out_dir: Path = DEFAULT_DATA_DIR, seed: int = 42, sqlite: bool = False) -> dict:
    rng = random.Random(seed)
    fake = Faker("en_IN")
    fake.seed_instance(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    employees = make_employees(rng, fake)
    shifts = make_schedules(rng, employees)
    days = make_days(rng, employees, shifts)

    planter = Planter(rng, employees, days)
    planter.over_weekly_limit()
    unpaid_weeks = planter.reserve_unpaid_overtime()
    planter.missed_punch()
    planter.overlapping_punches()
    planter.missed_meal_break()
    planter.short_rest()

    pay = make_pay_summary(days)
    plant_unpaid_overtime(rng, planter, pay, unpaid_weeks)
    swaps, swap_key = make_swaps(rng, employees, shifts)

    # flatten punches and give them ids in time order
    punches = []
    for (emp, d), day in sorted(days.items()):
        for p in sorted(day["punches"], key=lambda p: (p["ts"], p["type"])):
            punches.append({"employee_id": emp, "location_id": p["loc"], "shift_date": d,
                            "punch_type": p["type"], "timestamp": p["ts"].isoformat(timespec="minutes")})
    for i, p in enumerate(punches, start=1):
        p["punch_id"] = f"P{i:05d}"

    pay_rows = [{"employee_id": r["employee_id"], "week_start": r["week_start"],
                 "regular_hours": f"{r['regular_min'] / 60:.2f}",
                 "overtime_hours": f"{r['overtime_min'] / 60:.2f}"} for r in pay.values()]
    key = sorted(planter.key, key=lambda r: (r["error_type"], r["employee_id"], r["date"]))
    for i, r in enumerate(key, start=1):
        r["error_id"] = f"X{i:03d}"
    for s in shifts:
        s["start"] = s["start"].isoformat(timespec="minutes")
        s["end"] = s["end"].isoformat(timespec="minutes")

    tables = {
        "locations": ([dict(zip(("location_id", "name", "site_type"), l)) for l in LOCATIONS],
                      ["location_id", "name", "site_type"]),
        "employees": (employees, ["employee_id", "name", "email", "phone", "home_location_id", "role",
                                  "skills", "employment_type", "weekly_hour_limit", "shift_template"]),
        "schedules": (shifts, ["shift_id", "employee_id", "location_id", "date", "start", "end",
                               "meal_minutes", "required_skill"]),
        "punches": (punches, ["punch_id", "employee_id", "location_id", "shift_date", "punch_type", "timestamp"]),
        "pay_summary": (pay_rows, ["employee_id", "week_start", "regular_hours", "overtime_hours"]),
        "swap_requests": (swaps, ["request_id", "shift_id", "requester_id", "taker_id",
                                  "requested_at", "note", "status"]),
        "answer_key_timesheet": (key, ["error_id", "error_type", "employee_id", "location_id",
                                       "date", "how_planted"]),
        "answer_key_swaps": (swap_key, ["request_id", "expected_decision", "expected_failed_check", "why"]),
    }
    for name, (rows, fields) in tables.items():
        write_csv(out_dir / f"{name}.csv", rows, fields)

    if sqlite:  # optional: the same tables in one SQLite file
        db = out_dir / "punchpilot.db"
        db.unlink(missing_ok=True)
        con = sqlite3.connect(db)
        for name, (_rows, fields) in tables.items():
            with open(out_dir / f"{name}.csv", newline="", encoding="utf-8") as f:
                rows = list(csv.reader(f))[1:]
            con.execute(f"CREATE TABLE {name} ({', '.join(fields)})")
            con.executemany(f"INSERT INTO {name} VALUES ({', '.join('?' * len(fields))})", rows)
        con.commit()
        con.close()

    return {name: len(rows) for name, (rows, _f) in tables.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate the synthetic PunchPilot data set.")
    ap.add_argument("--out", default=str(DEFAULT_DATA_DIR), help="output folder (default: data/)")
    ap.add_argument("--seed", type=int, default=42, help="random seed (default: 42)")
    ap.add_argument("--sqlite", action="store_true", help="also write data/punchpilot.db")
    args = ap.parse_args()
    counts = generate(Path(args.out), args.seed, args.sqlite)
    print(f"Wrote synthetic data to {args.out} (seed {args.seed}):")
    for name, n in counts.items():
        print(f"  {name + '.csv':28} {n:>5} rows")


if __name__ == "__main__":
    main()
