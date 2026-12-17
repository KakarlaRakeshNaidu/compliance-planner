"""Write an evaluation run as JSON (every answer, for tracing) and a short markdown summary."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from planner.evaluation.runner import EvalRun, ScenarioResult


def run_json(run: EvalRun, about: dict[str, Any]) -> dict[str, Any]:
    summary = run.summary()
    drafts = [r.raw_draft for r in run.results if r.raw_draft is not None]
    return {
        "run": {
            **about,
            "complete": run.complete,
            "stopped_because": run.stopped_because,
        },
        "measures": {
            "accuracy": round(summary.accuracy, 4),
            "accuracy_expected_documents_only": round(summary.strict_accuracy, 4),
            "hallucination_rate": round(summary.hallucination_rate, 4),
            "cost_per_answer_usd": round(summary.cost_per_answer_usd, 6),
            "p50_latency_ms": summary.p50_latency_ms,
            "p95_latency_ms": summary.p95_latency_ms,
        },
        "counts": {
            "answers": summary.answers,
            "failed": sum(r.status == "failed" for r in run.results),
            "key_points": summary.key_points,
            "claims": summary.claims,
            "not_judged": summary.not_judged,
        },
        "judge_cost_usd": round(run.judge_cost_usd, 6),
        # What verify caught: a note for the write-up, not a measure.
        "raw_draft_check": {
            "claims": sum(claims for claims, _ in drafts),
            "failing_code_check": sum(flagged for _, flagged in drafts),
        },
        "scenarios": [_scenario(result) for result in run.results],
    }


def _scenario(result: ScenarioResult) -> dict[str, Any]:
    scored = result.record.scored
    return {
        "id": result.scenario.id,
        "kind": result.scenario.kind,
        "screening": result.scenario.screening,
        "status": result.status,
        "error": result.error,
        "judged": scored.judged,
        "cost_usd": result.record.cost_usd,
        "latency_ms": result.record.latency_ms,
        "queued_ms": result.queued_ms,
        "repaired": result.repaired,
        "key_points": [asdict(point) for point in scored.points],
        "claims": scored.claims,
        "raw_draft": (
            None
            if result.raw_draft is None
            else {
                "claims": result.raw_draft[0],
                "failing_code_check": result.raw_draft[1],
            }
        ),
        "answer": None if result.response is None else result.response.model_dump(),
    }


def run_markdown(data: dict[str, Any]) -> str:
    about, measures, counts = data["run"], data["measures"], data["counts"]
    covered = sum(
        p["covered"] for s in data["scenarios"] for p in s["key_points"] if s["judged"]
    )
    flagged = sum(
        status != "supported"
        for s in data["scenarios"]
        if s["judged"]
        for status in s["claims"].values()
    )
    models = ", ".join(f"{step} {model}" for step, model in about["models"].items())
    lines = [
        "# Evaluation report",
        "",
        f"Set: `{about['eval']}`, {counts['answers']} answers. Models: {models}. Judge: {about['judge']}.",
    ]
    if not about["complete"]:
        lines += [
            "",
            f"**Incomplete:** {about['stopped_because']}. Run the same command again to resume.",
        ]
    lines += [
        "",
        "| Measure | Value |",
        "| --- | --- |",
        f"| Accuracy | {measures['accuracy']:.2f} ({covered} of {counts['key_points']} key points) |",
        f"| Hallucination rate | {measures['hallucination_rate']:.2f} ({flagged} of {counts['claims']} claims) |",
        f"| Cost per answer | ${measures['cost_per_answer_usd']:.5f} |",
        f"| Latency p50 / p95 | {measures['p50_latency_ms'] / 1000:.1f} s / {measures['p95_latency_ms'] / 1000:.1f} s |",
        "",
        f"Judge spend, not in cost per answer: ${data['judge_cost_usd']:.5f}. "
        "Latency leaves out time spent waiting for a model's per-minute window. "
        f"Failed answers: {counts['failed']}. Answers the judge could not score: {counts['not_judged']}.",
        "",
        "| Scenario | Kind | Key points covered | Claims flagged | Cost | Latency | Repaired |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in data["scenarios"]:
        points = s["key_points"]
        got = (
            f"{sum(p['covered'] for p in points)} of {len(points)}"
            if s["judged"]
            else "not judged"
        )
        bad = sum(status != "supported" for status in s["claims"].values())
        lines.append(
            f"| {s['id']} | {s['kind']} | {got} | {bad} of {len(s['claims'])} | "
            f"${s['cost_usd']:.5f} | {s['latency_ms'] / 1000:.1f} s | {'yes' if s['repaired'] else 'no'} |"
        )
    missed = [
        f"- {s['id']} ({p['section']}): {p['point']}"
        for s in data["scenarios"]
        if s["judged"]
        for p in s["key_points"]
        if not p["covered"]
    ]
    if missed:
        lines += ["", "Missed key points:", "", *missed]
    raw = data["raw_draft_check"]
    lines += [
        "",
        f"Before verify, {raw['failing_code_check']} of {raw['claims']} drafted claims had no citation "
        "or no quote found on the cited page; verify repaired or removed them.",
        "",
    ]
    return "\n".join(lines)


def report_path(path: Path, complete: bool) -> Path:
    """Where a run writes: a run that stopped early, or chose nothing, writes
    `<name>.partial<suffix>` so the last complete report is kept."""
    return path if complete else path.with_name(f"{path.stem}.partial{path.suffix}")


def write_reports(data: dict[str, Any], json_path: Path) -> Path:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    markdown_path = json_path.with_suffix(".md")
    markdown_path.write_text(run_markdown(data), encoding="utf-8")
    return markdown_path
