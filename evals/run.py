"""End-to-end eval runner.

Usage:
    uv run python -m evals.run
    EVAL_SKIP_JUDGE=1 uv run python -m evals.run     # skip the LLM judge to save spend
    EVAL_MODES=direct uv run python -m evals.run     # only direct mode (default: both)
    EVAL_TRIALS=3   uv run python -m evals.run       # average over N trials per case (default 1)

Runs every EvalCase through every requested graph mode, applies all graders,
prints a per-case pass/fail table and a per-mode summary.

Multi-trial aggregation (per Anthropic's "Demystifying evals" — single trials
are noisy, especially for the LLM judge):
  - classifier: must pass *unanimously* across N trials.
  - trajectory: must pass *unanimously* — sev1 invariants don't get averaged.
  - judge: passes when the *median* score is >= production threshold (4/5).
"""
from __future__ import annotations

import os
import statistics
import sys

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

from evals.dataset import CASES, EvalCase, load_tickets  # noqa: E402
from evals.graders import GraderResult, classifier_grader, judge_grader, trajectory_grader  # noqa: E402
from src.agents import build_graph  # noqa: E402


def _build_state(ticket: dict) -> dict:
    return {
        "ticket_id": ticket["id"],
        "subject": ticket["subject"],
        "body": ticket["body"],
        "customer_tier": ticket["customer_tier"],
        "path": [],
        "metrics": [],
    }


def run_trial(graph, ticket: dict, case: EvalCase, *, skip_judge: bool) -> tuple[dict, list[GraderResult]]:
    final = graph.invoke(_build_state(ticket))
    results: list[GraderResult] = [classifier_grader(case, final), trajectory_grader(case, final)]
    if not skip_judge:
        results.append(judge_grader(case, final, ticket["body"]))
    return final, results


def aggregate(trial_results: list[list[GraderResult]]) -> dict[str, GraderResult]:
    """Collapse N trials × M graders into M aggregated GraderResults.

    Trajectory + classifier: unanimous pass required.
    Judge: median score; passes when median >= 4/5 (matches per-trial threshold).
    """
    by_grader: dict[str, list[GraderResult]] = {}
    for trial in trial_results:
        for r in trial:
            by_grader.setdefault(r.name, []).append(r)

    out: dict[str, GraderResult] = {}
    for name, results in by_grader.items():
        n = len(results)
        n_pass = sum(1 for r in results if r.passed)
        scores = [r.score for r in results if r.score is not None]
        if name == "judge" and scores:
            median = statistics.median(scores)
            passed = median >= 0.8  # 4/5 normalized
            detail = f"median={median:.2f} over {n} trials ({n_pass}/{n} passed individually)"
            score = median
        else:
            passed = n_pass == n
            score = (sum(scores) / len(scores)) if scores else None
            detail = f"{n_pass}/{n} trials passed"
            if not passed:
                # surface the first failing-trial detail so the operator sees what went wrong
                first_fail = next((r for r in results if not r.passed), None)
                if first_fail:
                    detail += f" — first fail: {first_fail.detail}"
        out[name] = GraderResult(name=name, passed=passed, score=score, detail=detail)
    return out


def run_mode(mode_name: str, with_reflection: bool, *, skip_judge: bool, trials: int) -> pd.DataFrame:
    suffix = f", trials={trials}" if trials > 1 else ""
    print(f"\n=== mode: {mode_name} (with_reflection={with_reflection}{suffix}) ===")
    graph = build_graph(with_reflection=with_reflection)
    tickets = load_tickets()

    rows: list[dict] = []
    for case in CASES:
        ticket = tickets[case.ticket_id]
        trial_results: list[list[GraderResult]] = []
        last_final: dict = {}
        try:
            for _ in range(trials):
                final, results = run_trial(graph, ticket, case, skip_judge=skip_judge)
                trial_results.append(results)
                last_final = final
        except Exception as e:  # one bad case shouldn't abort the suite
            print(f"  {case.ticket_id} ERROR: {e!r}")
            rows.append({"id": case.ticket_id, "mode": mode_name, "error": repr(e)})
            continue

        agg = aggregate(trial_results)
        row = {"id": case.ticket_id, "mode": mode_name}
        for name, r in agg.items():
            row[f"{name}_pass"] = r.passed
            row[f"{name}_score"] = r.score
            row[f"{name}_detail"] = r.detail
        rows.append(row)
        verdict = " ".join(("✓" if r.passed else "✗") + name[:1] for name, r in agg.items())
        print(f"  {case.ticket_id}  {verdict}  ({(last_final.get('path') or ['?'])[-1]})")
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    pass_cols = [c for c in df.columns if c.endswith("_pass")]
    return df.groupby("mode")[pass_cols].mean().round(2).rename_axis(index="mode")


def main() -> int:
    skip_judge = os.environ.get("EVAL_SKIP_JUDGE") == "1"
    modes_env = os.environ.get("EVAL_MODES", "direct,reflection")
    modes = [m.strip() for m in modes_env.split(",") if m.strip()]
    trials = max(1, int(os.environ.get("EVAL_TRIALS", "1")))

    frames = []
    if "direct" in modes:
        frames.append(run_mode("direct", with_reflection=False, skip_judge=skip_judge, trials=trials))
    if "reflection" in modes:
        frames.append(run_mode("reflection", with_reflection=True, skip_judge=skip_judge, trials=trials))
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
