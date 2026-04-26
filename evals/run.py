"""End-to-end eval runner.

Usage:
    uv run python -m evals.run
    EVAL_SKIP_JUDGE=1 uv run python -m evals.run     # skip the LLM judge to save spend
    EVAL_MODES=direct uv run python -m evals.run     # only direct mode (default: both)

Runs every EvalCase through every requested graph mode, applies all graders,
prints a per-case pass/fail table and a per-mode summary.
"""
from __future__ import annotations

import os
import sys

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

from evals.dataset import CASES, EvalCase, load_tickets  # noqa: E402
from evals.graders import GraderResult, classifier_grader, judge_grader, trajectory_grader  # noqa: E402
from src.agents import build_graph  # noqa: E402


def run_case(graph, ticket: dict, case: EvalCase, *, skip_judge: bool) -> tuple[dict, list[GraderResult]]:
    state = {
        "ticket_id": ticket["id"],
        "subject": ticket["subject"],
        "body": ticket["body"],
        "customer_tier": ticket["customer_tier"],
        "path": [],
        "metrics": [],
    }
    final = graph.invoke(state)

    results: list[GraderResult] = [
        classifier_grader(case, final),
        trajectory_grader(case, final),
    ]
    if not skip_judge:
        results.append(judge_grader(case, final, ticket["body"]))
    return final, results


def run_mode(mode_name: str, with_reflection: bool, *, skip_judge: bool) -> pd.DataFrame:
    print(f"\n=== mode: {mode_name} (with_reflection={with_reflection}) ===")
    graph = build_graph(with_reflection=with_reflection)
    tickets = load_tickets()

    rows: list[dict] = []
    for case in CASES:
        ticket = tickets[case.ticket_id]
        try:
            final, results = run_case(graph, ticket, case, skip_judge=skip_judge)
        except Exception as e:  # one bad case shouldn't abort the suite
            print(f"  {case.ticket_id} ERROR: {e!r}")
            rows.append({"id": case.ticket_id, "mode": mode_name, "error": repr(e)})
            continue
        row = {"id": case.ticket_id, "mode": mode_name}
        for r in results:
            row[f"{r.name}_pass"] = r.passed
            row[f"{r.name}_score"] = r.score
            row[f"{r.name}_detail"] = r.detail
        rows.append(row)
        verdict = " ".join(("✓" if r.passed else "✗") + r.name[:1] for r in results)
        print(f"  {case.ticket_id}  {verdict}  ({(final.get('path') or ['?'])[-1]})")
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    pass_cols = [c for c in df.columns if c.endswith("_pass")]
    return df.groupby("mode")[pass_cols].mean().round(2).rename_axis(index="mode")


def main() -> int:
    skip_judge = os.environ.get("EVAL_SKIP_JUDGE") == "1"
    modes_env = os.environ.get("EVAL_MODES", "direct,reflection")
    modes = [m.strip() for m in modes_env.split(",") if m.strip()]

    frames = []
    if "direct" in modes:
        frames.append(run_mode("direct", with_reflection=False, skip_judge=skip_judge))
    if "reflection" in modes:
        frames.append(run_mode("reflection", with_reflection=True, skip_judge=skip_judge))
    df = pd.concat(frames, ignore_index=True)

    print("\n=== Per-grader pass rate by mode ===")
    print(summarize(df).to_string())

    print("\n=== Failures ===")
    fails = df[df.filter(like="_pass").apply(lambda r: not r.all(), axis=1)]
    if fails.empty:
        print("  (none)")
    else:
        for _, row in fails.iterrows():
            for col in [c for c in df.columns if c.endswith("_pass")]:
                if not row[col]:
                    grader = col.removesuffix("_pass")
                    print(f"  {row['id']:6} [{row['mode']:10}] {grader:11} → {row[f'{grader}_detail']}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
