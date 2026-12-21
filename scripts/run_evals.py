"""Run the evaluation set against the live models and print a scorecard.

Usage:
    python scripts/run_evals.py                 # all cases
    python scripts/run_evals.py --only acc txn  # cases whose id starts with these prefixes

Each case runs in a fresh conversation with a fresh simulated bank. The scorecard is
printed and written to evals/results/ (git-ignored).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from support_assistant.config import Settings
from support_assistant.core_banking import build_demo_bank
from support_assistant.demo import build_assistant, build_knowledge
from support_assistant.evaluation import CaseResult, load_cases, score_case, summarise, to_markdown
from support_assistant.llm import LLMError, MistralLLM

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "evals" / "cases.jsonl"
RESULTS_DIR = ROOT / "evals" / "results"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="*", default=[], help="case id prefixes to run")
    parser.add_argument(
        "--pause", type=float, default=1.0, help="seconds between cases, to avoid rate limits"
    )
    args = parser.parse_args()

    settings = Settings.from_env()
    llm = MistralLLM(settings)
    knowledge = build_knowledge(llm)
    print(f"Help-page search mode: {knowledge.mode}")

    cases = [
        c for c in load_cases(CASES) if not args.only or c.case_id.startswith(tuple(args.only))
    ]
    results: list[CaseResult] = []
    for case in cases:
        assistant = build_assistant(settings, llm, knowledge, bank=build_demo_bank())
        try:
            result = score_case(case, assistant.send(case.message))
        except LLMError as error:
            result = CaseResult(case=case, category="error", error=str(error)[:120])
        results.append(result)
        mark = "PASS" if result.passed else "FAIL"
        print(f"[{mark}] {case.case_id:<7} {result.category:<11} {result.latency_ms:>6} ms  "
              f"{case.message[:60]}")  # fmt: skip
        time.sleep(args.pause)

    card = summarise(results)
    models = f"router {settings.router_model}, agents {settings.agent_model}"
    report = to_markdown(card, results, models)
    print("\n" + report)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    (RESULTS_DIR / f"scorecard-{stamp}.md").write_text(report, encoding="utf-8")
    raw = [
        {
            **asdict(r.case),
            "category": r.category,
            "checks": r.checks,
            "latency_ms": r.latency_ms,
            "reply": r.reply,
            "trace": r.trace,
            "error": r.error,
        }
        for r in results
    ]
    (RESULTS_DIR / f"results-{stamp}.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")
    print(f"Saved to {RESULTS_DIR.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
