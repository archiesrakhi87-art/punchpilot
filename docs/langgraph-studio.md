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

- **Python 3.11 or newer.** Check with `python --version`.
- **A free LangSmith account and API key.** The Studio page itself is hosted by
  LangChain at smith.langchain.com and connects to the server on your laptop.
  LangChain's docs ask for a LangSmith API key, and you sign in on that page.
  I found no fully offline version of the Studio page in the current docs.
- **Your Groq key** in `.env`, as for the terminal run. Or no key at all, with
  the scripted model (see [Without a Groq key](#without-a-groq-key)).

## Run it in Docker (easiest on Windows)

The Studio server can run in Docker next to n8n, so nothing is installed in
Windows and Windows Smart App Control can't block it. You need Docker Desktop
running and the `.env` file in the project folder (with `GROQ_API_KEY`, or
`PUNCHPILOT_STUDIO_MODEL=scripted` for no key).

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
| stop it | `docker compose -f docker-compose.studio.yml down` |
| pick up new code after `git pull` | `docker compose -f docker-compose.studio.yml up -d --build` |
| pick up a changed `.env` | `docker compose -f docker-compose.studio.yml up -d --force-recreate` |

Its approval queue lives in the Docker volume `studio_state`, apart from the
one on your laptop and the one wfm-mcp uses for n8n. The rest of this page
(tool picks, the approval pause, the scripted model) works the same.

## Set it up without Docker (Windows PowerShell)

1. Update the project and install the Studio extra:

   ```powershell
   cd C:\Users\archi\Documents\punchpilot
   .venv\Scripts\Activate.ps1
   git pull
   pip install -e ".[dev,studio]"
   ```

   A local change you have in another file (such as `docker-compose.yml`)
   stays as it is. If `git pull` ever refuses because of one, run
   `git stash`, then `git pull`, then `git stash pop`.

2. Make a LangSmith API key: sign up at smith.langchain.com, then open
   **Settings > API Keys** and create a key.

3. Add these lines to the `.env` file in the project folder (git ignores it):

   ```
   LANGSMITH_API_KEY=your-langsmith-key
   LANGSMITH_TRACING=false
   ```

   `LANGSMITH_TRACING=false` keeps your runs on your laptop instead of sending
   traces to LangSmith.

## Run it

1. Start the local server from the project folder:

   ```powershell
   $env:LANGGRAPH_CLI_NO_ANALYTICS = "1"   # optional: no usage statistics from the CLI
   python -m langgraph_cli dev
   ```

   `python -m langgraph_cli dev` is the same as `langgraph dev`, and it works
   even when the `langgraph` command isn't on your PATH.

   It reads `langgraph.json` and prints three addresses. The Studio one looks
   like `https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024`,
   and your browser opens it. Sign in to LangSmith there if it asks.

2. In Studio, pick the **punchpilot** graph. The left side shows the diagram.

3. In the **request** box type:

   ```
   Audit site L1 for the week of 2026-11-02
   ```

   and press **Submit**. Each step lights up on the diagram while it runs.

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

The changes go to the same approval queue as the terminal run
(`data/approvals.db`), so `punchpilot-manager list` shows them too.

For each new request, start a **new thread** in Studio. A new request on an
old thread also works: the intake step clears the earlier messages and
results, but the list of guardrail events keeps growing on that thread.

## Without a Groq key

Set the scripted stand-in model before you start the server, either as a line
in `.env`:

```
PUNCHPILOT_STUDIO_MODEL=scripted
```

or for one session in PowerShell: `$env:PUNCHPILOT_STUDIO_MODEL = "scripted"`.
It uses no key and no Groq tokens. It always audits site L1 for the week of
2 Nov and suggests the same two changes; the MCP server, rule engine,
guardrails and approval pause are all real. Remove the line to go back to
Groq.

## Stop it

Press `Ctrl+C` in the PowerShell window.

## If something goes wrong

- **The Studio page can't reach the server:** some browsers (Safari, Brave with
  shields up) block pages from talking to `127.0.0.1`. Try Chrome or Edge, or
  run `langgraph dev --tunnel` and connect Studio to the tunnel address it prints.
- **"An Application Control policy has blocked this file" (WinError 4551):**
  Windows blocked a program that newer Studio servers start (core-server).
  The `studio` extra installs langgraph-api 0.18, which runs without it. If you
  installed a newer one before, run `pip install -e ".[dev,studio]"` again.
- **"langgraph is not recognized":** the command isn't on your PATH, for
  example because pip installed into your main Python and not into `.venv`.
  Run `python -m langgraph_cli dev` instead; it does the same.
- **"Blocking call to ...":** the dev server stops code that waits on files or
  the network inside its event loop. `langgraph dev --allow-blocking` runs anyway.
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
