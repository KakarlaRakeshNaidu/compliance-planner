"""Write what the search tried (optimize.csv, optimize.md) and what it chose (selected.yaml)."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path

import yaml

from planner.core.config import ModelEntry
from planner.optimize.search import Outcome, Trial, capable

CSV_COLUMNS = [
    "stage",
    "n_scenarios",
    "analyze",
    "draft",
    "repair",
    "accuracy",
    "hallucination_rate",
    "cost_per_answer_usd",
    "p50_latency_ms",
    "p95_latency_ms",
    "status",
    "note",
]


def write_csv(trials: Sequence[Trial], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(CSV_COLUMNS)
        for t in trials:
            s = t.summary
            writer.writerow(
                [
                    t.stage,
                    t.n_scenarios,
                    t.combo.analyze,
                    t.combo.draft,
                    t.combo.draft,
                    "" if s is None else f"{s.accuracy:.4f}",
                    "" if s is None else f"{s.hallucination_rate:.4f}",
                    "" if s is None else f"{s.cost_per_answer_usd:.6f}",
                    "" if s is None else s.p50_latency_ms,
                    "" if s is None else s.p95_latency_ms,
                    t.status,
                    t.note,
                ]
            )


def fallbacks(
    step: str,
    chosen: str,
    passing: Sequence[str],
    models: Sequence[ModelEntry],
    cost: dict[str, float],
) -> list[str]:
    """Passing models on other providers, cheapest first, then the other
    models on the chosen model's provider, cheapest first. A shared key or an
    outage usually takes out one provider, so another provider goes first.
    """
    entries = {m.id: m for m in models}
    home = entries[chosen].provider_name
    elsewhere = sorted(
        (m for m in passing if m != chosen and entries[m].provider_name != home),
        key=lambda m: (cost[m], m),
    )
    alongside = sorted(
        (m.id for m in models if m.id != chosen and m.provider_name == home),
        key=lambda m: (cost[m], m),
    )
    return elsewhere + alongside


def selection(
    outcome: Outcome, models: Sequence[ModelEntry], cost: dict[str, dict[str, float]]
) -> dict[str, dict[str, object]]:
    """selected.yaml's steps. cost[step][model] is the measured cost per answer."""
    assert outcome.chosen is not None
    combo = outcome.chosen.combo
    steps: dict[str, dict[str, object]] = {}
    for step in ("analyze", "draft"):
        model = combo.model(step)
        steps[step] = {
            "model": model,
            "fallbacks": fallbacks(
                step,
                model,
                outcome.survivors.get(step, []),
                capable(models, step),
                cost[step],
            ),
        }
    # Repair is never measured on its own; it follows the draft model.
    steps["repair"] = dict(steps["draft"])
    return steps


def write_selected(
    path: Path,
    outcome: Outcome,
    models: Sequence[ModelEntry],
    cost: dict[str, dict[str, float]],
    bar: float,
) -> None:
    chosen = outcome.chosen
    assert chosen is not None and chosen.summary is not None
    verdict = "meets" if outcome.passed else "does not meet"
    header = [
        "# Written by optimize. Edit models.yaml and rerun optimize rather than editing this file.",
        f"# Chosen: {chosen.combo}, which {verdict} --min-quality {bar:.2f}:",
        f"# accuracy {chosen.summary.accuracy:.2f} on {chosen.n_scenarios} scenarios, "
        f"cost per answer ${chosen.summary.cost_per_answer_usd:.5f}.",
    ]
    body = yaml.safe_dump({"steps": selection(outcome, models, cost)}, sort_keys=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(header) + "\n" + body, encoding="utf-8")


def before_after(outcome: Outcome) -> tuple[str, float | None, float | None]:
    """Cost per answer of the baseline ("before") and the choice ("after").

    Both on the same scenarios: the full set, or the screening ones when the
    baseline could not be run in full.
    """
    chosen = outcome.chosen
    found: tuple[str, float | None, float | None] = ("full set", None, None)
    for stage, name in (("screen", "screening scenarios"), ("full", "full set")):
        cost = {
            t.combo: t.summary.cost_per_answer_usd
            for t in outcome.trials
            if t.stage == stage and t.summary is not None
        }
        before = cost.get(outcome.baseline)
        after = None if chosen is None else cost.get(chosen.combo)
        if before is not None and after is not None:
            found = (name, before, after)
    return found


def markdown(outcome: Outcome, bar: float, judge: str) -> str:
    scenarios, before, after = before_after(outcome)
    lines = [
        "# Optimizer report",
        "",
        f"Bar: accuracy {bar:.2f}. Baseline: {outcome.baseline}. Judge: {judge} (not searched).",
        "",
    ]
    lines += [f"- {message}" for message in outcome.messages]
    if outcome.chosen is not None:
        lines += [
            "",
            f"Chosen: **{outcome.chosen.combo}** (repair uses the draft model).",
        ]
    lines += [
        "",
        f"Cost per answer on the {scenarios}: before {_usd(before)} (baseline), after {_usd(after)} (chosen).",
        "",
        "| Stage | Scenarios | Analyze | Draft | Accuracy | Hallucination | Cost/answer | p50 | p95 | Status |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for t in outcome.trials:
        s = t.summary
        figures = (
            ["", "", "", "", ""]
            if s is None
            else [
                f"{s.accuracy:.2f}",
                f"{s.hallucination_rate:.2f}",
                f"${s.cost_per_answer_usd:.5f}",
                f"{s.p50_latency_ms / 1000:.1f} s",
                f"{s.p95_latency_ms / 1000:.1f} s",
            ]
        )
        status = t.status if not t.note else f"{t.status}: {t.note}"
        lines.append(
            f"| {t.stage} | {t.n_scenarios} | {t.combo.analyze} | {t.combo.draft} | "
            + " | ".join(figures)
            + f" | {status} |"
        )
    lines += [
        "",
        "Accuracy and the other measures are defined in eval/README.md. The search selects on the same "
        "scenarios it reports on, so these numbers are likely a little better than on new scenarios.",
        "",
    ]
    return "\n".join(lines)


def _usd(value: float | None) -> str:
    return "not measured" if value is None else f"${value:.5f}"
