#!/usr/bin/env python3
"""
Calculate pass@k, discovery@k, interaction@k, identify@k, and
P(Interaction | Identify) for each k from the experiment-results workbook.

Expected workbook layout (one model/agent per sheet):
    Task | Type | Test 0 | Test 1 | ... | Test n-1

Each task has one row per metric. Blank separator rows are allowed.
The baseline may omit Identify; that metric will simply be absent.

P(Interaction | Identify) uses the same unbiased @k estimator as the other
metrics: P(Inter@k AND Identify@k) / P(Identify@k). It requires a task to
have both Identify and Interaction rows; Test i of the Identify row is
assumed to correspond to Test i of the Interaction row. Tasks where
Identify never succeeded count as 0 at every k. Scores are averaged across
tasks per k. In the Per-Task Metrics sheet, 'successes' for this metric is
the number of attempts where both Identify and Interaction succeeded.

Usage:
    python calculate_metrics.py results.xlsx
    python calculate_metrics.py results.xlsx --output metrics.xlsx
    python calculate_metrics.py results.xlsx --max-k 5
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Optional

import pandas as pd


METRIC_ALIASES = {
    "pass": "pass",
    "discovery": "discovery",
    "interact": "interaction",
    "interaction": "interaction",
    "identify": "identify",
    "identification": "identify",
}


def estimate_at_k(successes: int, attempts: int, k: int) -> float:
    """Unbiased pass@k-style estimator for one task and one metric."""
    if not 1 <= k <= attempts:
        raise ValueError(f"k must be between 1 and {attempts}; got {k}")

    failures = attempts - successes
    if failures < k:
        probability_of_no_success = 0.0
    else:
        probability_of_no_success = (
            math.comb(failures, k) / math.comb(attempts, k)
        )
    return 1.0 - probability_of_no_success


def normalize_type(value: object) -> Optional[str]:
    if pd.isna(value):
        return None
    key = str(value).strip().lower()
    return METRIC_ALIASES.get(key)


def calculate_sheet(
    df: pd.DataFrame,
    sheet_name: str,
    max_k: Optional[int] = None,
) -> tuple[list[dict], list[dict]]:
    """Return aggregate and per-task metric results for one worksheet."""
    required = {"Task", "Type"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Sheet '{sheet_name}' is missing required columns: {sorted(missing)}"
        )

    test_columns = [
        col for col in df.columns
        if str(col).strip().lower().startswith("test")
    ]
    if not test_columns:
        raise ValueError(
            f"Sheet '{sheet_name}' has no attempt columns named 'Test 0', etc."
        )

    n_attempts = len(test_columns)
    last_k = max_k if max_k is not None else n_attempts
    if not 1 <= last_k <= n_attempts:
        raise ValueError(
            f"Sheet '{sheet_name}' has {n_attempts} attempts; "
            f"--max-k must be between 1 and {n_attempts}."
        )

    working = df.copy()
    working["Task"] = working["Task"].ffill()

    per_task = []
    for _, row in working.iterrows():
        metric = normalize_type(row["Type"])
        if metric is None:
            continue

        task = row["Task"]
        if pd.isna(task):
            raise ValueError(
                f"Found a '{row['Type']}' row without a task in '{sheet_name}'."
            )

        values = pd.to_numeric(row[test_columns], errors="coerce")
        if values.isna().any():
            bad_cols = values[values.isna()].index.tolist()
            raise ValueError(
                f"Missing/non-numeric attempt values in sheet '{sheet_name}', "
                f"task '{task}', metric '{metric}', columns {bad_cols}."
            )

        if not values.isin([0, 1]).all():
            raise ValueError(
                f"Attempt values must be binary (0/1). Found invalid values "
                f"in sheet '{sheet_name}', task '{task}', metric '{metric}'."
            )

        successes = int(values.sum())
        per_task.append({
            "sheet": sheet_name,
            "task": str(task),
            "metric": metric,
            "successes": successes,
            "attempts": n_attempts,
            "values": [int(v) for v in values],
        })

    task_df = pd.DataFrame(per_task)
    if task_df.empty:
        raise ValueError(f"No recognized metric rows found in '{sheet_name}'.")

    # A task/metric should appear only once in a worksheet.
    duplicates = task_df.duplicated(["task", "metric"], keep=False)
    if duplicates.any():
        repeated = task_df.loc[duplicates, ["task", "metric"]].to_dict("records")
        raise ValueError(
            f"Duplicate task/metric rows in '{sheet_name}': {repeated}"
        )

    aggregate_results = []
    per_task_results = []

    for metric in ["pass", "discovery", "interaction", "identify"]:
        subset = task_df[task_df["metric"] == metric]
        if subset.empty:
            continue

        for k in range(1, last_k + 1):
            estimates = []
            for record in subset.to_dict("records"):
                score = estimate_at_k(
                    successes=record["successes"],
                    attempts=record["attempts"],
                    k=k,
                )
                estimates.append(score)
                per_task_results.append({
                    "sheet": sheet_name,
                    "task": record["task"],
                    "metric": metric,
                    "k": k,
                    "successes": record["successes"],
                    "attempts": record["attempts"],
                    "score": score,
                })

            aggregate_results.append({
                "sheet": sheet_name,
                "metric": metric,
                "k": k,
                "num_tasks": len(estimates),
                "score": sum(estimates) / len(estimates),
            })

    # P(Interaction | Identify) for each k, using the same unbiased @k
    # estimator as the other metrics: score = P(Inter@k AND Identify@k) /
    # P(Identify@k). numerator uses the count of attempts where both Identify
    # and Interaction succeeded; denominator uses the Identify success count.
    # Test i of the Identify row is assumed to correspond to Test i of the
    # Interaction row for the same task. Tasks where the denominator is 0
    # (Identify never succeeded) count as 0.
    identify_by_task = {
        record["task"]: record
        for record in task_df[task_df["metric"] == "identify"].to_dict("records")
    }
    interaction_by_task = {
        record["task"]: record
        for record in task_df[task_df["metric"] == "interaction"].to_dict("records")
    }

    conditional_tasks = []
    for task, identify in identify_by_task.items():
        interaction = interaction_by_task.get(task)
        if interaction is None:
            continue

        both_successes = sum(
            1
            for i_val, x_val in zip(identify["values"], interaction["values"])
            if i_val == 1 and x_val == 1
        )
        conditional_tasks.append((task, both_successes, identify["successes"]))

    for k in range(1, last_k + 1):
        estimates = []
        for task, both_successes, identify_successes in conditional_tasks:
            numerator = estimate_at_k(
                successes=both_successes,
                attempts=n_attempts,
                k=k,
            )
            denominator = estimate_at_k(
                successes=identify_successes,
                attempts=n_attempts,
                k=k,
            )
            score = numerator / denominator if denominator else 0.0
            estimates.append(score)
            per_task_results.append({
                "sheet": sheet_name,
                "task": task,
                "metric": "p_interaction_given_identify",
                "k": k,
                "successes": both_successes,
                "attempts": n_attempts,
                "score": score,
            })

        if estimates:
            aggregate_results.append({
                "sheet": sheet_name,
                "metric": "p_interaction_given_identify",
                "k": k,
                "num_tasks": len(estimates),
                "score": sum(estimates) / len(estimates),
            })

    return aggregate_results, per_task_results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calculate pass@k-style experiment metrics from Excel."
    )
    parser.add_argument("--input", help="Path to the input .xlsx workbook", default='results.xlsx')
    parser.add_argument(
        "--output",
        default=None,
        help="Output .xlsx path (default: <input>_metrics.xlsx)",
    )
    parser.add_argument(
        "--max-k",
        type=int,
        default=None,
        help="Largest k to calculate (default: number of attempts per task)",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input workbook not found: {input_path}")

    output_path = (
        Path(args.output)
        if args.output
        else input_path.with_name(f"{input_path.stem}_metrics.xlsx")
    )

    workbook = pd.ExcelFile(input_path)
    all_aggregates = []
    all_per_task = []

    for sheet_name in workbook.sheet_names:
        df = pd.read_excel(input_path, sheet_name=sheet_name)
        aggregates, per_task = calculate_sheet(
            df=df,
            sheet_name=sheet_name,
            max_k=args.max_k,
        )
        all_aggregates.extend(aggregates)
        all_per_task.extend(per_task)

    summary_df = pd.DataFrame(all_aggregates)
    per_task_df = pd.DataFrame(all_per_task)

    # Human-readable percentage column, while retaining the numeric score.
    summary_df["score_percent"] = summary_df["score"] * 100
    per_task_df["score_percent"] = per_task_df["score"] * 100

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Aggregate Metrics", index=False)
        per_task_df.to_excel(writer, sheet_name="Per-Task Metrics", index=False)

    print(f"\nResults saved to: {output_path}\n")
    print(
        summary_df.pivot_table(
            index=["sheet", "k"],
            columns="metric",
            values="score",
        ).round(4).to_string()
    )


if __name__ == "__main__":
    main()