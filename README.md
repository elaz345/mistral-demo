# Retail banking support assistant (prototype)

A multi-agent customer support assistant for retail banking, built on Mistral models.
Prepared as a prototype for the BNP Paribas Customer Support scenario in the Mistral
Deployment Strategist interview. All customer data is simulated.

The assistant can:

- **Answer general questions** from the bank's help pages, citing its source.
- **Answer personal questions** such as balance and recent transactions, for the logged-in customer only.
- **Carry out card actions**: lock a card after one tap, unlock it after a one-time code.
- **Hand over to a human adviser** with a written summary.

> Status: work in progress. Sections marked *TBD* are filled in as each task lands.

## Architecture

*TBD (task T6).* In short: input guardrails → router → specialist agents
(FAQ, account, transaction, handoff) → policy layer → simulated core banking → output checks.

## Quick start

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env               # then add your MISTRAL_API_KEY to .env
```

Run the app: *TBD (task T7).*

## Project layout

```text
src/support_assistant/   application code
tests/                   unit tests (pytest)
docs/                    design notes and AI-usage log
```

## Development

```bash
pytest            # run the tests
ruff check .      # lint
ruff format .     # format
```

## Design decisions

*TBD.* Recorded as they are made.

## How this was built

Built with an AI coding assistant under human direction and review.
See [docs/ai-usage.md](docs/ai-usage.md).
