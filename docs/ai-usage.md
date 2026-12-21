# How AI was used to build this prototype

This prototype was built with Claude (Anthropic) as a coding assistant. I set the
direction, made the design decisions and reviewed every change before it was committed.
This page records how we worked so the process can be checked.

## Workflow

1. **Requirements first.** I shared the interview brief; we agreed what the prototype
   must prove (it works, it is safe, it is production-minded, and every line can be explained).
2. **Design before code.** We discussed scope, architecture and UX, and reviewed static
   UI mock-ups before any code was written.
3. **Small tasks.** The build was split into ten tasks (T0–T9), each small enough to review.
4. **Human review gate.** For each task the assistant built the code and ran the tests and
   linter; I reviewed the summary and the diff and approved it before anything was committed.
5. **Traceable commits.** One commit per task, each marked
   `Co-Authored-By: Claude` so the AI contribution is visible in the history.

## Decisions I made

| Decision | Choice | Reason |
| --- | --- | --- |
| Orchestration | Hand-written Python, no agent framework | Easier to explain line by line; runs the same on-premises |
| Card actions | Risk tiers: lock after one tap, unlock with a one-time code, no transfers | Locking only protects the customer; unlocking is where fraud risk sits |
| Customer identity | Taken from the session, never from the model | The model cannot be talked into reading another customer's data |
| UI | Customer view plus engineer view with a live flow diagram | Shows user experience and architecture in one demo |
| Branding | Neutral design, green accent, "Powered by Mistral" as text; no client logos | Professional and cannot be mistaken for a real bank app |
| Theme | Light mode, fixed | Reads better over screen share |
| Language | English UI; French understood and answered | Multilingual support matters for a French bank |

## Quality checks

- Every module with logic has unit tests (`pytest`).
- Code is linted and formatted with `ruff`.
- API keys live in `.env`, which is git-ignored; `.env.example` documents the settings.
- *TBD:* evaluation scorecard results (task T8).
