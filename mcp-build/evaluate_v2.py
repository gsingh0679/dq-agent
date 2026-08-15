"""
Evaluate v2: Compare Week 1 vs Week 2 DQ Agent Performance.

Compares baseline (Week 1 direct function calls) vs MCP agent (Week 2)
on data quality detection accuracy, efficiency, and overhead.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def load_json_file(path: str) -> Any:
    """Load and parse JSON file.

    Args:
        path: Path to JSON file

    Returns:
        Parsed JSON content

    Raises:
        FileNotFoundError: If file doesn't exist
        json.JSONDecodeError: If JSON is invalid
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with open(file_path, "r") as f:
        return json.load(f)


def load_ground_truth(ground_truth_path: str = "data/ground_truth.json") -> Dict[str, List[int]]:
    """Load ground truth data.

    Args:
        ground_truth_path: Path to ground_truth.json

    Returns:
        Dict mapping issue_type → list of expected row indices
    """
    data = load_json_file(ground_truth_path)

    ground_truth = {}
    for issue in data:
        issue_type = issue["issue_type"]
        rows = issue["rows"]
        ground_truth[issue_type] = rows

    return ground_truth


def load_week1_metrics(eval_results_path: str = "eval_results.json") -> Dict[str, Any]:
    """Load Week 1 baseline metrics.

    Args:
        eval_results_path: Path to eval_results.json

    Returns:
        Week 1 metrics dict
    """
    return load_json_file(eval_results_path)


def load_week2_results(agent_log_path: str = "mcp-build/agent_run_log_v2.json") -> Dict[str, Any]:
    """Load Week 2 agent run results.

    Args:
        agent_log_path: Path to agent_run_log_v2.json

    Returns:
        Week 2 agent run log
    """
    return load_json_file(agent_log_path)


def compute_metrics(
    ground_truth: Dict[str, List[int]],
    detected: Dict[str, Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """
    Compute precision, recall, F1 for each issue type.

    Args:
        ground_truth: Dict of issue_type → expected row indices
        detected: Dict of issue_type → {count, row_indices}

    Returns:
        Dict of issue_type → {TP, FP, FN, precision, recall, f1}
    """
    metrics = {}

    for issue_type in ground_truth:
        expected_rows = set(ground_truth[issue_type])
        detected_data = detected.get(issue_type, {"row_indices": []})
        detected_rows = set(detected_data.get("row_indices", []))

        # Calculate confusion matrix
        tp = len(expected_rows & detected_rows)  # True positives
        fp = len(detected_rows - expected_rows)  # False positives
        fn = len(expected_rows - detected_rows)  # False negatives

        # Calculate metrics (avoid division by zero)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * (precision * recall) / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        metrics[issue_type] = {
            "expected_rows": len(expected_rows),
            "detected_rows": len(detected_rows),
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    return metrics


def compute_overall_metrics(issue_metrics: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compute overall metrics across all issue types.

    Args:
        issue_metrics: Dict of issue_type → metrics

    Returns:
        Overall metrics dict
    """
    total_tp = sum(m["true_positives"] for m in issue_metrics.values())
    total_fp = sum(m["false_positives"] for m in issue_metrics.values())
    total_fn = sum(m["false_negatives"] for m in issue_metrics.values())
    total_expected = sum(m["expected_rows"] for m in issue_metrics.values())
    total_detected = sum(m["detected_rows"] for m in issue_metrics.values())

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = (
        2 * (precision * recall) / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "total_expected_rows": total_expected,
        "total_detected_rows": total_detected,
        "true_positives": total_tp,
        "false_positives": total_fp,
        "false_negatives": total_fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def extract_week1_metrics(week1_data: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Extract Week 1 metrics by issue type.

    Args:
        week1_data: Week 1 eval_results.json

    Returns:
        Dict of issue_type → Week 1 metrics
    """
    metrics_by_type = {}

    for item in week1_data.get("per_issue_type", []):
        issue_type = item["issue_type"]
        metrics_by_type[issue_type] = {
            "precision": item["precision"],
            "recall": item["recall"],
            "f1": item["f1"],
            "predicted_rows": item["predicted_rows"],
        }

    return metrics_by_type


def print_comparison_table(
    week1_by_type: Dict[str, Dict[str, Any]],
    week2_by_type: Dict[str, Dict[str, Any]],
) -> None:
    """Print side-by-side comparison table.

    Args:
        week1_by_type: Week 1 metrics by issue type
        week2_by_type: Week 2 metrics by issue type
    """
    print("\n" + "=" * 120)
    print("WEEK 1 vs WEEK 2 COMPARISON")
    print("=" * 120)

    # Header
    print(
        f"{'Issue Type':<20} | "
        f"{'W1 Prec':<8} | {'W2 Prec':<8} | {'Δ':<6} | "
        f"{'W1 Recall':<9} | {'W2 Recall':<9} | {'Δ':<6} | "
        f"{'W1 F1':<6} | {'W2 F1':<6} | {'Δ':<6}"
    )
    print("-" * 120)

    # Issue types
    all_types = set(week1_by_type.keys()) | set(week2_by_type.keys())
    for issue_type in sorted(all_types):
        w1 = week1_by_type.get(issue_type, {})
        w2 = week2_by_type.get(issue_type, {})

        w1_prec = w1.get("precision", 0.0)
        w2_prec = w2.get("precision", 0.0)
        prec_delta = w2_prec - w1_prec

        w1_recall = w1.get("recall", 0.0)
        w2_recall = w2.get("recall", 0.0)
        recall_delta = w2_recall - w1_recall

        w1_f1 = w1.get("f1", 0.0)
        w2_f1 = w2.get("f1", 0.0)
        f1_delta = w2_f1 - w1_f1

        print(
            f"{issue_type:<20} | "
            f"{w1_prec:<8.3f} | {w2_prec:<8.3f} | {prec_delta:+6.3f} | "
            f"{w1_recall:<9.3f} | {w2_recall:<9.3f} | {recall_delta:+6.3f} | "
            f"{w1_f1:<6.3f} | {w2_f1:<6.3f} | {f1_delta:+6.3f}"
        )

    # Overall
    print("-" * 120)
    w1_overall = week1_by_type.get("__overall__", {})
    w2_overall = week2_by_type.get("__overall__", {})

    w1_prec = w1_overall.get("precision", 0.0)
    w2_prec = w2_overall.get("precision", 0.0)
    prec_delta = w2_prec - w1_prec

    w1_recall = w1_overall.get("recall", 0.0)
    w2_recall = w2_overall.get("recall", 0.0)
    recall_delta = w2_recall - w1_recall

    w1_f1 = w1_overall.get("f1", 0.0)
    w2_f1 = w2_overall.get("f1", 0.0)
    f1_delta = w2_f1 - w1_f1

    print(
        f"{'OVERALL':<20} | "
        f"{w1_prec:<8.3f} | {w2_prec:<8.3f} | {prec_delta:+6.3f} | "
        f"{w1_recall:<9.3f} | {w2_recall:<9.3f} | {recall_delta:+6.3f} | "
        f"{w1_f1:<6.3f} | {w2_f1:<6.3f} | {f1_delta:+6.3f}"
    )
    print("=" * 120)


def main() -> None:
    """Main evaluation entry point."""
    try:
        print("Loading data...", flush=True)

        # Load all data
        ground_truth = load_ground_truth()
        week1_data = load_week1_metrics()
        week2_data = load_week2_results()

        # Compute Week 2 metrics
        print("Computing Week 2 metrics...", flush=True)
        week2_detected = week2_data.get("dq_issues", {})
        week2_metrics = compute_metrics(ground_truth, week2_detected)
        week2_overall = compute_overall_metrics(week2_metrics)

        # Extract Week 1 metrics by type
        week1_by_type = extract_week1_metrics(week1_data)
        week1_by_type["__overall__"] = week1_data.get("overall", {})

        # Add overall to Week 2
        week2_by_type = {
            issue_type: {
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "predicted_rows": metrics["detected_rows"],
            }
            for issue_type, metrics in week2_metrics.items()
        }
        week2_by_type["__overall__"] = week2_overall

        # Calculate additional metrics
        week1_metrics_data = week1_data.get("overall", {})
        week1_duration = week1_data.get("duration_seconds", 0)
        week2_duration = week2_data.get("metrics", {}).get("duration_seconds", 0)
        week2_tool_calls = week2_data.get("metrics", {}).get("successful_calls", 0)

        # Estimate abstraction overhead
        if week2_tool_calls > 0:
            overhead_ms = (week2_duration - week1_duration) * 1000 / week2_tool_calls
        else:
            overhead_ms = 0

        # Build comparison dict
        comparison = {
            "precision_delta": week2_overall["precision"] - week1_metrics_data.get("precision", 0),
            "recall_delta": week2_overall["recall"] - week1_metrics_data.get("recall", 0),
            "f1_delta": week2_overall["f1"] - week1_metrics_data.get("f1", 0),
            "duration_w1_seconds": week1_duration,
            "duration_w2_seconds": week2_duration,
            "duration_delta_seconds": week2_duration - week1_duration,
            "tool_calls_w1": week1_data.get("tool_calls", 5),  # Estimate: 5 tools
            "tool_calls_w2": week2_data.get("metrics", {}).get("successful_calls", 0),
            "abstraction_overhead_ms": overhead_ms,
        }

        # Determine summary
        f1_delta = comparison["f1_delta"]
        if f1_delta >= -0.001:  # Allow for floating point error
            summary = f"Week 2 maintains {week2_overall['f1']:.3f} F1 with MCP abstraction. "
        else:
            summary = f"Week 2 F1: {week2_overall['f1']:.3f} vs Week 1: {week1_metrics_data.get('f1', 0):.3f}. "

        if overhead_ms > 0:
            summary += f"MCP subprocess overhead: ~{overhead_ms:.1f} ms per tool call."
        else:
            summary += "Minimal MCP subprocess overhead."

        # Build final results
        results = {
            "week1_metrics": week1_data,
            "week2_metrics": {
                "timestamp": week2_data.get("timestamp"),
                "csv_file": week2_data.get("csv_file"),
                "total_rows": week2_data.get("total_rows"),
                "dq_issues": week2_metrics,
                "overall": week2_overall,
                "metrics": week2_data.get("metrics", {}),
            },
            "comparison": comparison,
            "summary": summary,
        }

        # Write results to file
        output_path = Path("mcp-build/eval_v2_results.json")
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)

        print(f"\nResults saved to {output_path}")

        # Print comparison table
        print_comparison_table(week1_by_type, week2_by_type)

        # Print summary
        print(f"\n📊 SUMMARY:")
        print(f"{summary}")
        print()

        # Print detailed metrics
        print("Week 1 Overall Metrics:")
        w1_overall = week1_data.get("overall", {})
        print(f"  Precision: {w1_overall.get('precision', 0):.3f}")
        print(f"  Recall:    {w1_overall.get('recall', 0):.3f}")
        print(f"  F1:        {w1_overall.get('f1', 0):.3f}")

        print("\nWeek 2 Overall Metrics:")
        print(f"  Precision: {week2_overall['precision']:.3f}")
        print(f"  Recall:    {week2_overall['recall']:.3f}")
        print(f"  F1:        {week2_overall['f1']:.3f}")

        print("\nPerformance Comparison:")
        print(f"  Week 1 Duration: {comparison['duration_w1_seconds']:.2f}s")
        print(f"  Week 2 Duration: {comparison['duration_w2_seconds']:.2f}s")
        print(f"  Difference:      {comparison['duration_delta_seconds']:+.2f}s")
        print(f"  MCP Overhead:    ~{comparison['abstraction_overhead_ms']:.1f} ms/call")

    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("\nMake sure the following files exist:")
        print("  - data/ground_truth.json")
        print("  - eval_results.json")
        print("  - mcp-build/agent_run_log_v2.json")
        exit(1)
    except json.JSONDecodeError as e:
        print(f"Error parsing JSON: {e}")
        exit(1)
    except Exception as e:
        print(f"Unexpected error: {e}")
        exit(1)


if __name__ == "__main__":
    main()
