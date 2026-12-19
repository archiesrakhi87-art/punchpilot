# ShiftSense (working name)

An AI agent project for timesheet audits and shift swaps, built in phases.
This repo is **phase 1: the data and the rule engine**. There is no AI in
this phase on purpose: overtime, meal breaks and rest gaps are exact maths,
so plain Python does them and later phases let a model explain and propose.

> **All data in this repo is synthetic.** It is made up by
> `shiftsense.generate` with the Faker library. No real employer, employee
> or payroll data is used. Emails use `example.com` and phone numbers start
> with `+91 00`, which no real number does. The pay rules are round demo
> numbers, not legal advice and not any country's labour law.

## What phase 1 does

- Makes a fake workforce: 60 employees at 3 sites (store, warehouse, clinic),
  4 weeks of planned shifts and about 4,300 clock punches.
- Plants **120 timesheet errors**, 20 of each type, and writes an answer key:

  | Error type | Meaning |
  |---|---|
  | missed_punch | an IN or OUT punch is missing |
  | overlapping_punches | clocked in at a second site while still clocked in |
  | unpaid_overtime | overtime worked but paid as regular time |
  | missed_meal_break | no meal, a meal under 30 min, or a meal that started after hour 5 |
  | short_rest | under 11 hours off between two shifts |
  | over_weekly_limit | worked past the person's weekly hour limit |

- Makes **40 shift swap requests** where the right decision is known
  (16 approve, 6 declines for each of 4 reasons).
- Checks everything with a plain-Python rule engine and scores it against
  the answer keys.

Current result (seed 42): **120 of 120 planted errors found, 0 false flags,
40 of 40 swap decisions correct.**

## Rules (`config/pay_rules.yaml`)

- Overtime after 8 hours in a day, or after 48 regular hours in a week
- A day over 5 hours needs a meal break of at least 30 minutes, starting by the end of hour 5
- At least 11 hours of rest between shifts
- One rule block per site, so each site can change on its own later

## Project layout

```
config/pay_rules.yaml        the rules, in one readable file
data/                        generated CSVs (committed so reviewers can open them)
src/shiftsense/
  generate.py                makes the data, plants errors, writes answer keys
  rules.py                   loads pay_rules.yaml
  data.py                    reads the CSVs
  timesheet.py               turns punches into work days
  checks.py                  the six timesheet checks
  swaps.py                   the swap request checks
  audit.py                   runs the checks and scores them against the answer keys
tests/                       pytest tests (unit cases + the 120-error test)
.github/workflows/tests.yml  runs pytest on every push
```

## Run it

Windows (PowerShell), from the project folder:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python -m shiftsense.generate      # rebuild data/ (seed 42)
python -m shiftsense.audit         # score the rule engine
pytest -v                          # run all tests
```

macOS / Linux: the same, with `python3 -m venv .venv` and `source .venv/bin/activate`.

Options: `python -m shiftsense.generate --seed 7 --out other_folder --sqlite`
and `python -m shiftsense.audit --show-findings`.

## Next phases

2. MCP server with read tools and masked output
3. LangGraph agent with an approval step
4. Guardrails
5. Evaluation and tracing
6. Demo and deploy
