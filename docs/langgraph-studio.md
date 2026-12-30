# Watch the agent in LangGraph Studio

LangGraph Studio draws PunchPilot's graph in your browser and lights up each
step as it runs. You can click any step to see what it did: which tools the
model picked and with what arguments, what each tool returned, the report it
drafted, and the pause where a manager approves or rejects each change.

```
intake -> guard_input -> plan <-> tools -> draft -> guard_output -> propose -> approval -> finish
                           |                  (budget_stop if the token budget runs out)
```

It is the same graph as the terminal run (`punchpilot-agent`), with the same
guardrails and the same Groq model from `config/agent.yaml`. The wfm-mcp
server runs inside the same process on the synthetic data in `data/`.
All data is synthetic.

## What you need

- **A free LangSmith account.** The Studio page is always LangChain's web page
  at smith.langchain.com; you sign in there, and the free Developer plan is
  enough. Whichever way you run it, Docker or pip, your computer only runs the
  graph server, and the page in your browser connects to it. I found no fully
  offline version of the Studio page in the current docs.
- **A LangSmith API key, only for the Trace tab.** Without one, Studio still
  draws the graph and runs it, and shows a "LangSmith API key missing" banner.
  See [Turn on the Trace tab](#turn-on-the-trace-tab-optional).
- **Your Groq key** in `.env`, as for the terminal run. Or no key at all, with
  the scripted model (see [Without a Groq key](#without-a-groq-key)).
- **Docker Desktop** for the Docker way (the one to use on Windows), or
  **Python 3.11 or newer** for the pip way.

## Run it in Docker (use this on Windows)

On Windows, Smart App Control can block the compiled files that the Studio
server installs with pip (`core-server` and `jsonschema_rs`, error WinError
4551). In Docker the server runs inside a Linux container, so nothing is
installed in Windows and nothing can be blocked. It runs next to n8n in Docker
Desktop. You need Docker Desktop running and the `.env` file in the project
folder (with `GROQ_API_KEY`, or `PUNCHPILOT_STUDIO_MODEL=scripted` for no key).

```powershell
cd C:\Users\archi\Documents\punchpilot
git pull
docker compose -f docker-compose.studio.yml up -d --build
```

The first build takes a few minutes. After that the container stays in Docker
Desktop as **punchpilot-studio** and starts again with Docker, like n8n. Then
open Studio in your browser:

```
https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024
```

or click **Connect a local server** in Studio and enter `http://127.0.0.1:2024`.
The address `http://127.0.0.1:2024` on its own only answers `{"ok":true}`;
that is the server, not the Studio page.

| To | Run |
|---|---|
| see what it is doing | `docker compose -f docker-compose.studio.yml logs -f` |
| stop it, keeping the container | `docker compose -f docker-compose.studio.yml stop` |
| start it again | `docker compose -f docker-compose.studio.yml start` |
| remove the container | `docker compose -f docker-compose.studio.yml down` |
| pick up new code after `git pull` | `docker compose -f docker-compose.studio.yml up -d --build` |
| pick up a changed `.env` | `docker compose -f docker-compose.studio.yml up -d --force-recreate` |

`down` keeps the approval queue: it lives in the Docker volume `studio_state`,
apart from the one on your laptop and the one wfm-mcp uses for n8n. Then go on
with [Run an audit in Studio](#run-an-audit-in-studio).

## Run it with pip (second option)

This runs the server straight in Windows. If Smart App Control blocks it
(WinError 4551), use Docker instead.

1. Update the project and install the Studio extra. Use `python -m pip`, not
   `pip`: if pip installs into your main Python rather than `.venv`, its
   Scripts folder isn't on your PATH, so commands such as `langgraph` aren't
   found, but `python -m` always works.

   ```powershell
   cd C:\Users\archi\Documents\punchpilot
   git pull
   python -m pip install -e ".[dev,studio]"
   ```

   If you use `.venv`, activate it first with `.venv\Scripts\Activate.ps1`. If
   PowerShell refuses that script (execution policy), skip it; the commands
   on this page still work with `python -m`.

   A local change you have in another file (such as `docker-compose.yml`)
   stays as it is. If `git pull` ever refuses because of one, run
   `git stash`, then `git pull`, then `git stash pop`.

2. Start the local server from the project folder:

   ```powershell
   $env:LANGGRAPH_CLI_NO_ANALYTICS = "1"   # optional: no usage statistics from the CLI
   python -m langgraph_cli dev
   ```

   `python -m langgraph_cli dev` is the same as `langgraph dev`.

   It reads `langgraph.json` and prints three addresses. The Studio one looks
   like `https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024`,
   and your browser opens it. Sign in to LangSmith there if it asks.

3. To stop it, press `Ctrl+C` in the PowerShell window.

## Run an audit in Studio

1. In Studio, pick the **punchpilot** graph. The left side shows the diagram.

2. In the **request** box type:

   ```
   Audit site L1 for the week of 2026-11-02
   ```

   and press **Submit**. Each step lights up on the diagram while it runs.

## Turn on the Trace tab (optional)

The Trace tab shows each run in LangSmith. It sends your runs to LangSmith
(synthetic data only). Make a key at smith.langchain.com under
**Settings > API Keys**, then add these lines to `.env` (git ignores it):

```
LANGSMITH_API_KEY=your-langsmith-key
LANGSMITH_TRACING=true
```

Write each value with no quotes and no comment after it on the same line.
Then restart the server: in Docker,
`docker compose -f docker-compose.studio.yml up -d --force-recreate`; with pip,
`Ctrl+C` and start it again. `LANGSMITH_TRACING=false`, or leaving the lines
out, keeps runs on your computer.

## See how it picks its tools

- **plan:** click it in the run on the right. The model's message lists
  `tool_calls`: the tool it chose (for example `list_exceptions`) and the
  arguments it sent (`location_id`, `period`). It can only see the five read
  tools; the code that hands them over is `model.bind_tools(...)` in
  `src/punchpilot/agent.py`.
- **tools:** the answer each tool sent back, inside `<tool_data>` tags, after
  the guardrails checked it. The tools themselves are the `@mcp.tool`
  functions in `src/punchpilot/server.py`.
- **plan again:** after the results it either picks more tools or stops, and
  the graph moves to **draft**. That loop is the `plan <-> tools` edge.
- **draft, guard_output, propose:** the JSON report, what the output check
  kept or removed, and the changes queued for a manager.

## Approve or reject at the pause

When the run suggests changes it stops at **approval** and shows the pending
changes with their `change_id`, before and after values. Use Studio's
**Resume** box at the pause to send your answer as the manager, for example:

```json
{"manager_id": "M001", "decisions": {"C0001": "approve", "C0002": "reject"}}
```

Use the change ids that the pause shows: your queue may already hold changes
from earlier runs, so the numbers can be higher. A change you leave out stays
pending. M001 may approve at all three sites; M002, M003 and M004 only at their
own (see `config/guardrails.yaml`). The run then goes to **finish** with the
summary.

With the pip way, the changes go to the same approval queue as the terminal
run (`data/approvals.db`), so `punchpilot-manager list` shows them too. In
Docker they go to the container's own queue in the `studio_state` volume.

For each new request, start a **new thread** in Studio. A new request on an
old thread also works: the intake step clears the earlier messages and
results, but the list of guardrail events keeps growing on that thread.

## Without a Groq key

Set the scripted stand-in model before you start the server, either as a line
in `.env`:

```
PUNCHPILOT_STUDIO_MODEL=scripted
```

or, for the pip way, for one session in PowerShell:
`$env:PUNCHPILOT_STUDIO_MODEL = "scripted"`. In Docker, after changing `.env`,
run `docker compose -f docker-compose.studio.yml up -d --force-recreate`.
It uses no key and no Groq tokens. It always audits site L1 for the week of
2 Nov and suggests the same two changes; the MCP server, rule engine,
guardrails and approval pause are all real. Remove the line to go back to
Groq.

## If something goes wrong

- **The Studio page can't reach the server:** some browsers (Safari, Brave with
  shields up) block pages from talking to `127.0.0.1`. Try Chrome or Edge, or
  run `python -m langgraph_cli dev --tunnel` and connect Studio to the tunnel address it prints.
- **"An Application Control policy has blocked this file" (WinError 4551):**
  Windows Smart App Control blocked a compiled file from the pip install,
  such as `core-server.exe` (in newer Studio servers) or `jsonschema_rs`.
  The `studio` extra pins langgraph-api 0.18, which needs no `core-server`,
  but `jsonschema_rs` can still be blocked. Use
  [the Docker way](#run-it-in-docker-use-this-on-windows), where Windows has
  nothing to block.
- **"langgraph is not recognized":** the command isn't on your PATH, for
  example because pip installed into your main Python and not into `.venv`.
  Run `python -m langgraph_cli dev` instead; it does the same.
- **"Blocking call to ...":** the dev server stops code that waits on files or
  the network inside its event loop. `python -m langgraph_cli dev --allow-blocking` runs anyway (pip way only).
- **"GROQ_API_KEY is not set":** add the key to `.env`, or use the scripted model.
- **A Groq rate-limit error:** each live run makes several Groq calls (the guard
  models and the main model), like a terminal run. Wait a minute and try again.

## How it is wired

- `langgraph.json` names the graph: `punchpilot.studio:make_graph`.
- `src/punchpilot/studio.py` is the factory. Studio calls it for every run and
  every time it draws the graph. To draw, it builds the same graph with no
  model call, so no key is needed. For a run it opens the in-process wfm-mcp
  server and builds the graph with `build_agent(..., server=True)`.
- `server=True` means: the input is just `{"request": ...}`, an **intake** step
  turns it into the first message, and the graph has no checkpointer of its
  own, because Studio's server brings one. That is also what keeps the approval
  pause working across Studio's Resume.
- `tests/test_studio.py` runs the factory the way Studio does, through the
  pause and the manager's answer, with the scripted model.
