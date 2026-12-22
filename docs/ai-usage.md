# How AI was used to build this prototype

This prototype was built with Claude (Anthropic) as a coding assistant. I set the
direction, made the design decisions and reviewed every change before it was committed.
This page records how we worked so the process can be checked.

## Workflow

1. **Requirements first.** I shared the interview brief; we agreed what the prototype
   must prove (it works, it is safe, it is production-minded, and every line can be explained).
2. **Design before code.** We discussed scope, architecture and UX, and reviewed static
   UI mock-ups before any code was written.
3. **Small tasks.** The build was split into twelve tasks (T0–T11), each small enough to review.
4. **Human review gate.** For each task the assistant built the code and ran the tests and
   linter; I reviewed the summary and approved it before anything was committed.
5. **Traceable commits.** One commit per task (plus small fixes), each marked
   `Co-Authored-By: Claude` so the AI contribution is visible in the history.

## Tasks

| Task | Scope |
| --- | --- |
| T0 | Project structure, conventions, secrets kept out of git |
| T1 | Simulated core banking system (idempotent writes, audit log, outage switch) |
| T2 | Tool gateway: session identity, risk tiers, confirmations, one-time codes |
| T3 | Mistral client wrapper: fallback, timing, cost, connection check |
| T4 | Input and output guardrails |
| T5 | Help pages and grounded FAQ agent |
| T6 | Router, specialist agents, traced orchestrator, terminal chat |
| T7 | Streamlit UI: customer view and engineer view with flow diagram |
| T8 | Evaluation set (50 cases) and scorecard |
| T9 | README and final checks |
| T10 | Gaps found against the interviewer's guidance: amount check on account replies, handoff after two unresolved messages |
| T11 | Fixes from an independent review: no crash on a disallowed tool, a locked demo card for the unlock journey, accurate docs |
| T12 | Fixes from a review against the seven design questions: figures written by code, no false card-status claims, 24/7 line for stolen cards, customer ID on handoff tickets |

## Decisions I made

| Decision | Choice | Reason |
| --- | --- | --- |
| Orchestration | Hand-written Python, no agent framework | Easier to explain line by line; runs the same on-premises |
| Card actions | Risk tiers: lock after one tap, unlock with a one-time code, no transfers | Locking only protects the customer; unlocking is where fraud risk sits |
| Customer identity | Taken from the session, never from the model | The model cannot be talked into reading another customer's data |
| UI | Customer view plus engineer view with a live flow diagram | Shows user experience and architecture in one demo |
| Branding | Neutral design, green accent, "Powered by Mistral" as text; no client logos | Professional and cannot be mistaken for a real bank app |
| Theme | Light mode, fixed | Reads better over screen share |
| Language | English UI; French understood and answered, with an English version for engineers | Multilingual support matters for a French bank |
| Delivery | GitHub repository, one reviewed commit per task | Reviewable history |

## Problems found and fixed during the build

- **Mistral 5 Nano rejected `reasoning_effort="none"`.** The fallback model kept things working;
  I then made fallbacks record their reason, which showed the exact error, and set the router
  to `"low"`.
- **The linter flagged a fragile pattern** (a function defined inside a loop) in the help-page
  loader; it was restructured.
- **Screenshot checks of the UI** found that Streamlit strips inline SVG (the diagram is now
  embedded as an image), an overflowing audit log, truncated metrics, and IBANs labelled as card
  numbers; all fixed, with a test for the last one.
- **The first live evaluation scored 47/50.** Two normal card requests ("Unlock my Visa card",
  and the French "lock my Visa card") were blocked because the moderation model's *criminal*
  flag fired at scores around 0.6. I replaced the yes/no flag with per-category thresholds,
  added both messages as regression tests, and re-ran: 50/50, with every attack still blocked.
- **Review against the interviewer's guidance** found two gaps: nothing caught a confidently wrong
  number, and a customer could go round in circles. I added a check that every amount in an
  account reply matches the bank's data (otherwise the reply is rebuilt from the data), and a
  handoff after two unresolved messages in a row.
- **An independent review** (a separate AI agent that had not seen the build, reading the repo
  against the interview brief) found, among others, that a disallowed tool call could crash the
  account agent, that the unlock demo had no locked card to start from, and that some docs were
  out of date. I fixed those three and listed the rest under Limitations in the README.
- **A review against the seven design questions** found that whole amounts (€2,500) and swapped
  balances passed the amount check, that the model's wording could claim a card was locked when it
  wasn't, that a stolen card at 2am only got office hours, and that handoff tickets had no
  customer ID. I moved balance lines into code, added a card-status check, added the 24/7 line
  and a lock option to every stolen-card reply, and put the customer ID on tickets.

## Quality checks

- 110 unit and end-to-end tests (`pytest`), run with scripted models so no API key is needed,
  plus headless UI tests.
- Code is linted and formatted with `ruff`.
- API keys live in `.env`, which is git-ignored; `.env.example` documents the settings.
- Live checks against the Mistral API: `scripts/check_connection.py` and the evaluation
  scorecard (`scripts/run_evals.py`).
