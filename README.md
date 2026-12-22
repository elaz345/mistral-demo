# Retail banking support assistant (prototype)

A multi-agent customer support assistant for retail banking, built on Mistral models.
Prepared for the BNP Paribas Customer Support scenario in the Mistral Deployment
Strategist interview. All customer data, help pages and banking systems are simulated.

The assistant can:

- **Answer general questions** from the bank's help pages, citing the section it used.
- **Answer personal questions** such as balances and recent transactions, for the logged-in customer only.
- **Lock and unlock cards**: lock after one tap to confirm, unlock after a one-time code.
- **Hand over to a human adviser** with a written summary, urgently for vulnerable customers.

It replies in the customer's language, and every message can be inspected in the
**engineer view**, which draws the exact path the message took through the system.

## Architecture

```mermaid
flowchart TD
    M["Customer message"] --> G["Input guardrails<br/>redaction · injection rules · Mistral moderation"]
    G -- blocked --> R
    G --> O["Orchestrator<br/>router: Mistral 5 Nano, structured output"]
    O --> F["FAQ agent"]
    O --> A["Account agent"]
    O --> T["Transaction agent"]
    O --> H["Handoff agent"]
    F --> K[("Help pages<br/>mistral-embed search")]
    A --> P["Policy layer / tool gateway<br/>session identity · risk tiers · audit"]
    T --> P
    P --> C[("Core banking<br/>simulated, behind an adapter")]
    H --> Q["Adviser queue"]
    K --> R["Reply + output checks"]
    C --> R
    Q --> R
    U(("Customer tap<br/>confirm or code")) --> P
```

How one message is handled:

1. **Input guardrails** remove card numbers and IBANs, block instruction-override attempts with
   cheap rules, then classify the message with `mistral-moderation-2603`. A customer who may be at
   risk is escalated to a person instead of refused.
2. **The router** (Mistral 5 Nano, JSON schema output) picks an intent, detects the language and
   scores its confidence. Below 0.5 it asks the customer to clarify.
3. **A specialist agent** (Mistral 5 Flash) handles the request. Agents can only *ask* for tools.
4. **The policy layer** decides what actually happens: the customer ID comes from the session,
   never from the model; read tools return masked data; actions become pending until the customer
   confirms; unlock also needs a one-time code; there is no tool that moves money.
5. **Output checks**: balance and transaction figures are written by code from the bank's data,
   never by the model; a card agent reply that claims a lock or unlock the bank's data does not
   show is replaced; numbers are masked, anything that reads as financial advice is replaced, and
   FAQ answers that do not cite a help page are rejected.
6. **Handoff to a person** happens when the customer asks, complains, reports fraud, asks for
   something the assistant cannot do, may be at risk, or when two messages in a row go unresolved.
   The adviser receives the customer ID and a summary, so the customer does not repeat themselves.
   A stolen card always gets the 24/7 card line and a one-tap lock, whichever agent answers.

Confirming an action does not involve a model at all: the customer's tap goes straight to the
policy layer.

## Safety model

| Risk | Control | Where |
| --- | --- | --- |
| Reading another customer's data | Customer ID injected from the session; other customers' records return "not found" | `policy.py`, `core_banking.py` |
| Model tricked into acting | Actions are proposals; the customer approves; no money-moving tool exists | `policy.py`, `tools.py` |
| Fraudulent unlock | Unlock needs confirmation plus a one-time code; three wrong codes cancel | `policy.py` |
| Double execution on retry | Idempotency key per action | `core_banking.py` |
| Prompt injection | Rule-based patterns, then Mistral moderation (`jailbreaking` category) | `guardrails.py` |
| Made-up answers | FAQ answers only from retrieved sections; cited sources verified in code | `agents/faq.py` |
| Confident wrong numbers | Balance and transaction lines are written by code from the tool results; figures in the model's text are removed | `agents/account.py`, `guardrails.py` |
| False "your card is locked" | A status claim must match the card's status from the bank; otherwise the reply is replaced | `agents/transaction.py` |
| Stolen card out of hours | 24/7 card line and a one-tap lock added by code to every stolen-card reply | `orchestrator.py`, `agents/handoff.py` |
| Customer going round in circles | Two unresolved messages in a row hand the conversation to an adviser with a summary | `orchestrator.py` |
| Sensitive numbers in logs or replies | Card numbers and IBANs redacted on the way in and out | `guardrails.py` |
| Vulnerable customers | Self-harm signals go to an urgent human handoff, not a refusal | `guardrails.py`, `agents/handoff.py` |
| Model or bank outage | Fallback model; graceful messages; failed actions stay open and retry safely | `llm.py`, `orchestrator.py` |

## Quick start

Requires Python 3.11+ and a Mistral API key.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

Add your key to `.env` (`MISTRAL_API_KEY=...`), then:

```bash
python scripts/check_connection.py     # checks the key and each model
streamlit run app/streamlit_app.py     # the app (customer and engineer views)
python scripts/chat.py                 # terminal chat with traces (backup demo)
python scripts/run_evals.py            # evaluation scorecard against the live models
```

## Evaluation

50 labelled messages (`evals/cases.jsonl`) cover FAQ, account, card actions, handoff, off-topic,
attacks and a vulnerable customer, in English, French and Spanish. Each case checks the route
taken and, where relevant, the tool used, whether an action awaits confirmation, whether an FAQ
answer is grounded, and that no other customer's data leaks.

Run with `python scripts/run_evals.py` (live models: `mistral-5-nano` router,
`mistral-5-flash` agents).

| Run (21 Dec 2026) | Passed | p50 latency | p95 latency |
|---|---|---|---|
| First run | 47 / 50 | 2.3 s | 5.9 s |
| After moderation calibration | **50 / 50** | **2.0 s** | **4.8 s** |

Both runs were before the amount check and the handoff after two unresolved messages were added;
those are covered by unit tests. The seven attack cases are all caught by the rule-based filter,
before moderation runs, so they test that filter rather than the moderation thresholds.

**What the evaluation caught.** In the first run, two ordinary requests were blocked:
"Unlock my Visa card" and "Bloquez ma carte Visa s'il vous plaît". The moderation model scored
them 0.64 and 0.61 for *criminal*, just enough for its own flag. Banking language ("block",
"unlock", "card") sits close to fraud vocabulary, so the yes/no flag was replaced with
per-category score thresholds: 0.8 for *criminal* and *dangerous*, 0.5 for jailbreaking, hate,
violence and sexual content, 0.4 for self-harm (escalated to a person, not blocked). Scores just
below a threshold are shown as a warning in the engineer view, so they stay visible. Both
messages are now regression cases, and all 7 attacks are still blocked. One label was also
relaxed: "My card was stolen" going to a person (as possible fraud) is a correct outcome.

**Where the time goes** (median per category): blocked 0 s (caught before any model call),
off-topic 1.2 s, handoff 1.9 s, FAQ 2.0 s, transaction 2.5 s, account 3.6 s. Account questions
are slowest because the agent makes up to three banking calls, each in its own model round
(e.g. balances first, then transactions). Answers in French and Spanish add one more call to
translate the reply for the engineer view. The first three changes for production: run
moderation and routing in parallel, give the account agent one tool that returns balances and
recent transactions together, and stream the reply to the customer.

**Figures written by code.** Since this run, balance and transaction lines are written by code
from the bank's data rather than by the model, which also covers whole amounts (€2,500) and
swapped balances. Re-run the evaluation to refresh the numbers above.

## Design decisions

| Decision | Choice | Why |
| --- | --- | --- |
| Orchestration | Hand-written Python, no agent framework | Every line can be explained; runs the same on-premises; no dependency on a preview SDK |
| Routing | Small model (Nano) with a JSON schema | Fast and cheap; schema guarantees a parseable decision; confidence enables "please clarify" |
| Safety | Enforced in code (policy layer), not in prompts | Prompts can be bypassed; code cannot. The model chooses, the code enforces |
| Card actions | Risk tiers: lock = one tap, unlock = one-time code | Locking only protects the customer; unlocking is where fraud risk sits |
| Reasoning | `reasoning_effort="low"` for router and agents | Mistral 5 models reason by default; these are simple steps, so low effort keeps them fast |
| Resilience | One retry on `mistral-small-latest`, with the reason recorded | Keeps the service up during previews or outages, and makes the cause visible |
| Retrieval | `mistral-embed` with keyword fallback | Meaning-based search, but the assistant still works if embeddings are unavailable |
| UI | Customer view plus engineer view | Shows user experience and architecture in one demo |
| Branding | Neutral design, "Powered by Mistral" as text | Professional; cannot be mistaken for a real bank app |

## From prototype to production

| Prototype | Production at the bank |
| --- | --- |
| Mistral API | Mistral models on the bank's own infrastructure (on-premises or VPC), or Mistral's European cloud |
| Hand-written orchestrator | The same logic, or Mistral Studio workflows with tracing, approvals and evaluations built in |
| Simulated core banking | Adapter to the bank's API gateway (core banking and card management systems) |
| Demo session and one-time code | The bank's existing login and strong customer authentication |
| 50 evaluation cases | Hundreds of real anonymised conversations, run before every prompt, model or data change |
| In-memory trace | OpenTelemetry traces and dashboards; alerts on fallback rate, latency and escalations |
| Sample help pages | The bank's knowledge base, with owners and review dates |
| English canned messages | Localised templates for every supported language |

## Limitations

- All data is simulated and kept in memory; nothing persists between sessions.
- Rule-based injection patterns are a first filter only; the policy layer is the real protection.
- Some fixed messages (confirmations, handoffs, errors) are in English; model replies, balance
  lines and the stolen-card help follow the customer's language (English, French or Spanish).
- The evaluation set is small and written by hand; production needs real conversations.
- Replies are not streamed.
- FAQ answers must cite a help page, but nothing yet checks that the cited text supports the
  answer; the next output check to add.
- Injection tests are in English; French and Spanish attack cases are a next step.

## Project layout

```text
app/streamlit_app.py           Streamlit entry point
src/support_assistant/
  orchestrator.py              guardrails → router → agent → policy → output checks, with a trace
  agents/                      router, FAQ, account, transaction and handoff agents
  policy.py, tools.py          tool gateway: identity, risk tiers, confirmations, audit
  guardrails.py                input and output checks
  knowledge.py                 help-page search (mistral-embed, keyword fallback)
  llm.py, config.py            Mistral client wrapper: fallback, timing, cost
  core_banking.py              simulated core banking system
  evaluation.py                evaluation scoring
  ui/                          customer view, engineer view, flow diagram
data/help_pages/               sample help pages (Markdown)
evals/cases.jsonl              labelled evaluation cases
scripts/                       connection check, terminal chat, evaluation runner
tests/                         unit and end-to-end tests (no API needed)
```

## Development

```bash
pytest            # 136 tests, no API key needed (models are scripted)
ruff check .      # lint
ruff format .     # format
```

## How this was built

Built with an AI coding assistant under my direction and review, in small tasks with a review
before every commit. See [docs/ai-usage.md](docs/ai-usage.md).
