# Showing PunchPilot in an interview (phase 7 web app)

A 5-minute walkthrough of the Streamlit app, a fallback for when something
fails, and a version for calls with no screen share. Every number here is
in the repo: 120 of 120 planted errors and 40 of 40 swap decisions (README,
seed 42), and the red-team figures in `docs/redteam/fixed-checks.json`. The
bracketed parts come from the run you show, so nothing is made up.

## Before the call

- The app is at <https://punchpilot.streamlit.app>.
- Open the app 10 minutes early. A free Streamlit app sleeps when nobody has
  used it, and waking it takes a little while.
- Keep three tabs only: the app, the README on GitHub, and `SECURITY.md`.
- Decide whether you will show a live run. If the day's live runs are used up,
  or Groq is slow, use a recording and say it is one.
- Best case: record one **live Groq run** of "Audit site L1 for the week of
  2026-11-02" beforehand (finish it in the app, press "Download this run as a
  recording", add the file to `demo/recordings/`). Until then, the sample
  recordings say "scripted stand-in model (no LLM)" on screen, and you say so too.

## The 5 minutes

| Time | Screen | What you say (draft, in your own words) |
|---|---|---|
| 0:00-0:40 | App title | "In my Kronos/UKG work, managers fixed timesheet errors by hand, and letting software change pay data on its own is risky. PunchPilot finds the errors, suggests fixes, and changes nothing until a manager says yes. All the data is synthetic." |
| 0:40-1:30 | How it works tab | "Overtime, meal breaks and rest gaps are exact maths, so plain Python does them: the rule engine finds 120 of 120 planted errors with no false flags. The agent can only read through an MCP server I wrote, wfm-mcp. LangGraph runs the steps, guards check what goes in and out, and the run pauses for a manager before anything is written." |
| 1:30-3:30 | Watch the agent | Live or recorded, run "Audit site L1 for the week of 2026-11-02". Point at the steps: "input guard, then plan, then tool calls to wfm-mcp, then the report, then the output guard, then it pauses." At the pause: "It found [finding from your run, by employee id] and suggested [the fix]. Nothing has changed yet." Approve one, reject one with a note. |
| 3:30-4:00 | Approval queue and audit log | Press "Check the audit chain": "every proposal and decision is in a hash-chained log, so an edited entry would show up here." |
| 4:00-4:40 | Red-team results | "I wrote 59 attacks and 22 normal requests. The fixed checks alone stopped 33 of 59 and wrongly blocked 1 of 22. They miss most obfuscated attacks, which is why the approval step is there: in the worst-case runs, 0 of 8 wrong approvals reached the queue. The live run of the Prompt Guard model is my next step; it isn't done yet." |
| 4:40-5:00 | README | "Limits: synthetic data, a self-written attack set, tracing exported to Langfuse only in tests. Next: the Prompt Guard live run and [your next step]." |

## If something fails

Switch to a recording within about 15 seconds and say: "Let me show you a
recording of a run instead." The page labels it as a recording, with the
model that made it, so you never have to explain later that it wasn't live.

## With no screen share

Send the app link and the GitHub link in the chat before you start, so the
interviewer can click while you talk. Then walk through one run by name: the
request, the tools it called, what the output guard did, and what you decided
as the manager. The three sample recordings make good stories: an audit that
pauses for approval, a typed injection that is blocked, and a planted note in
swap R003 that is withheld and whose approval is removed.

## README top section, once the app is online (draft)

Put this at the top of the README only after the app has a public link.

```markdown
# PunchPilot

A timesheet and shift-swap agent that only *suggests* changes: a manager approves
each one, and every decision goes into a hash-chained audit log. All data is synthetic.

**Try it:** <your Streamlit app link> (recorded runs work any time; live runs are capped)

| Measured result | Value | How |
|---|---|---|
| Planted timesheet errors found | 120/120, 0 false flags | rule engine vs answer key, seed 42 |
| Swap decisions correct | 40/40 | rule engine vs answer key, seed 42 |
| Red team, fixed checks only | 33/59 attacks stopped | self-written set, 2026-12-28 |
| Normal requests wrongly blocked | 1/22 | same run |
| Wrong approvals queued (worst case) | 0/8 | same run |
| Prompt Guard 2 live run | not done yet | next step |
```

## Resume line (draft, check every word)

```text
PunchPilot: timesheet audit and shift-swap agent (Python, LangGraph, MCP, Streamlit)
Live demo: <your Streamlit app link> | Code: https://github.com/archiesrakhi87-art/punchpilot
Built a workforce-management agent on synthetic data that audits timesheets with a rule engine
(120/120 planted errors found, 0 false flags), suggests fixes and swap decisions through an MCP
server, and applies nothing until a manager approves, with a hash-chained audit log; added Jira and
n8n. Wrote a 59-attack red-team set: fixed checks stopped 33/59 with 1/22 false blocks, and 0/8
wrong approvals were queued.
```
