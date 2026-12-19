# ShiftSense (working name)

An AI agent project for timesheet audits and shift swaps, built in phases.
This repo now holds **phase 1 (the data and the rule engine)** and
**phase 2 (wfm-mcp, an MCP server over that data)**. There is still no AI
model in the code on purpose: overtime, meal breaks and rest gaps are exact
maths, so plain Python does them, and later phases let a model explain and
propose.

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

## What phase 2 adds: the wfm-mcp server

`wfm-mcp` puts the data and rule engine behind five tools that any MCP
client can call: the MCP Inspector, Claude Desktop, or the agent in phase 3.
It is built with `MCPServer` from the official MCP Python SDK (the SDK's
current name for FastMCP).

| Tool | What it returns | Limits |
|---|---|---|
| `get_timesheet(employee_id, period)` | punches, planned shifts, worked and paid hours for one person in one week | one person, one week |
| `list_exceptions(location_id, period, error_type?, limit?)` | errors the rule engine found, each with the punch ids to check it against | max 200 rows per call |
| `get_pay_rules(location_id)` | the rule set for one site | none |
| `check_swap(request_id)` | pass or fail for availability, skill, weekly limit and rest, plus a recommendation | read only |
| `find_cover(shift_id, limit?)` | people who could take a shift without breaking a rule, same site first | max 5 names |

How the server keeps the agent safe in this phase:

- **Read only.** Every tool is marked read-only and nothing changes data.
  The propose tools and the manager approval queue come in phase 3.
- **Typed inputs.** Ids and periods are checked against patterns
  (`E010`, `L1`, `2026-11-02`, `R001`, `S0001`) before a tool runs, and
  unknown ids get an error that lists the valid values.
- **Masked output.** Answers name people only by employee id. As a safety
  net, every answer also passes through `masking.py`, which swaps any
  employee name or email for the id and hides anything that looks like an
  email or phone number. (Phase 4 adds Microsoft Presidio for free text.)
- **Typed output.** Each tool returns a Pydantic model, so clients get an
  output schema, and later phases can check that every claim cites a punch,
  shift or request id the tools returned.

A pay period is one week, given by the Monday it starts. The data has four:
2026-11-02, 2026-11-09, 2026-11-16 and 2026-11-23.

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
  wfm_tools.py               the logic behind each MCP tool, as plain Python
  masking.py                 hides names, emails and phone numbers in every answer
  server.py                  the wfm-mcp server (MCP tools, typed inputs)
n8n/                         two importable n8n workflows that call wfm-mcp
tests/                       pytest tests (unit cases, the 120-error test, every MCP tool)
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

## Run the MCP server

```powershell
python -m shiftsense.server            # stdio (or just: wfm-mcp)
python -m shiftsense.server --transport streamable-http --port 8000   # http://127.0.0.1:8000/mcp
```

**MCP Inspector** (needs Node.js), from the project folder with the venv active:

```powershell
npx @modelcontextprotocol/inspector python -m shiftsense.server
```

**Claude Desktop**: add this to `claude_desktop_config.json`, with the full
path to the Python inside your venv, then restart Claude Desktop:

```json
{
  "mcpServers": {
    "wfm-mcp": {
      "command": "C:\\path\\to\\shiftsense\\.venv\\Scripts\\python.exe",
      "args": ["-m", "shiftsense.server"]
    }
  }
}
```

Then ask something like "Which timesheet errors are there at L1 in the week
of 2026-11-02?" and Claude Desktop will call `list_exceptions`.

## Use it from n8n

`n8n/` holds two workflows you can import into n8n (Workflows > Import from
File). Both use n8n's **AI Agent** with a **Groq Chat Model** (`openai/gpt-oss-120b`)
and an **MCP Client Tool** that calls wfm-mcp over HTTP.

| File | Trigger | What the agent does | Tools it may call |
|---|---|---|---|
| `weekly_timesheet_audit.json` | every Monday 8 AM, or by hand | lists errors per site for the week, adds detail where needed, emails the manager a summary | list_exceptions, get_timesheet, get_pay_rules |
| `shift_swap_request.json` | an n8n form asking for a swap request id | checks the request, suggests cover if it fails, emails the manager | check_swap, find_cover |

The agent can only read: the server has no tool that changes data, and the
email says the manager makes the final decision.

**Self-hosted n8n on the same computer**

1. Start the server over HTTP: `python -m shiftsense.server --transport streamable-http --port 8000`
2. Import a workflow file.
3. Open **Groq Chat Model** and pick (or create) your Groq credential.
4. Open **Email the manager** and pick your Gmail credential.
5. Open **Settings** and change `manager_email`. In the audit workflow,
   `period` is the pay week to check (the synthetic data has 2026-11-02,
   2026-11-09, 2026-11-16 and 2026-11-23), because "this week" has no data.
6. Click **Execute workflow** (audit) or open the form's test URL (swap).

If n8n runs in **Docker**, `127.0.0.1` inside the container is the container
itself. Start the server with `--host 0.0.0.0` and set the MCP Client Tool's
endpoint to `http://host.docker.internal:8000/mcp` (on Linux, add
`--add-host=host.docker.internal:host-gateway` to `docker run`). With
`--host 0.0.0.0` other devices on your network can reach the server too;
the data is synthetic, and access control comes in a later phase.

**n8n Cloud** can't see your computer, so the server must be reachable on
the internet at an `https://.../mcp` address (for example once it is
deployed in phase 6). Change the MCP Client Tool's endpoint to that address.

## Next phases

2. ~~MCP server with read tools and masked output~~ (done)
3. LangGraph agent, propose tools and an approval step
4. Guardrails
5. Evaluation and tracing
6. Demo and deploy
