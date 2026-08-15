import json
from collections import defaultdict
from typing import Dict, List, Set, Tuple


def load_json(file_path: str) -> dict:
    """Load JSON file."""
    with open(file_path, "r") as f:
        return json.load(f)


def extract_issues_from_transcript(transcript: list) -> Dict[str, Set[int]]:
    """Extract issues from tool results in transcript when final report is missing."""
    agent_issues = defaultdict(set)

    for entry in transcript:
        if entry.get("type") == "tool_result":
            result = entry.get("result", {})
            check_type = result.get("check")
            row_indices = result.get("row_indices", [])

            if check_type and row_indices:
                agent_issues[check_type].update(row_indices)

    return agent_issues


def extract_agent_issues(agent_log_path: str) -> Dict[str, Set[int]]:
    """Extract issues from agent_run_log.json keyed by issue_type."""
    agent_data = load_json(agent_log_path)
    final_report = agent_data.get("final_report", {})
    issues_found = final_report.get("issues_found", [])

    agent_issues = defaultdict(set)
    for issue in issues_found:
        issue_type = issue.get("issue_type")
        row_indices = issue.get("row_indices", [])
        if issue_type:
            agent_issues[issue_type].update(row_indices)

    # If no issues found in final report, try extracting from transcript
    if not agent_issues:
        transcript = agent_data.get("transcript", [])
        if transcript:
            agent_issues = extract_issues_from_transcript(transcript)

    return agent_issues


def extract_ground_truth_issues(ground_truth_path: str) -> Dict[str, Set[int]]:
    """Extract issues from ground_truth.json keyed by issue_type."""
    ground_truth = load_json(ground_truth_path)

    gt_issues = defaultdict(set)
    for item in ground_truth:
        issue_type = item.get("issue_type")
        rows = item.get("rows", [])
        if issue_type:
            gt_issues[issue_type].update(rows)

    return gt_issues


def calculate_metrics(predicted: Set[int], ground_truth: Set[int]) -> Tuple[float, float, float]:
    """Calculate precision, recall, and F1 score."""
    tp = len(predicted & ground_truth)
    fp = len(predicted - ground_truth)
    fn = len(ground_truth - predicted)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return precision, recall, f1


def evaluate():
    """Run evaluation and output results."""
    # Load data
    agent_issues = extract_agent_issues("agent_run_log.json")
    gt_issues = extract_ground_truth_issues("data/ground_truth.json")

    # Get all issue types
    all_issue_types = set(agent_issues.keys()) | set(gt_issues.keys())

    # Calculate metrics per issue type
    results = []
    for issue_type in sorted(all_issue_types):
        predicted = agent_issues.get(issue_type, set())
        ground_truth = gt_issues.get(issue_type, set())

        precision, recall, f1 = calculate_metrics(predicted, ground_truth)

        results.append({
            "issue_type": issue_type,
            "predicted_rows": len(predicted),
            "ground_truth_rows": len(ground_truth),
            "true_positives": len(predicted & ground_truth),
            "false_positives": len(predicted - ground_truth),
            "false_negatives": len(ground_truth - predicted),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4)
        })

    # Calculate overall metrics
    all_predicted_rows = set()
    all_gt_rows = set()
    for issue_type in all_issue_types:
        all_predicted_rows.update(agent_issues.get(issue_type, set()))
        all_gt_rows.update(gt_issues.get(issue_type, set()))

    overall_precision, overall_recall, overall_f1 = calculate_metrics(all_predicted_rows, all_gt_rows)

    # Save results to JSON
    eval_results = {
        "per_issue_type": results,
        "overall": {
            "total_predicted_rows": len(all_predicted_rows),
            "total_ground_truth_rows": len(all_gt_rows),
            "true_positives": len(all_predicted_rows & all_gt_rows),
            "false_positives": len(all_predicted_rows - all_gt_rows),
            "false_negatives": len(all_gt_rows - all_predicted_rows),
            "precision": round(overall_precision, 4),
            "recall": round(overall_recall, 4),
            "f1": round(overall_f1, 4)
        }
    }

    with open("eval_results.json", "w") as f:
        json.dump(eval_results, f, indent=2)

    # Print summary table
    print("\n" + "=" * 100)
    print("DATA QUALITY EVALUATION RESULTS")
    print("=" * 100)
    print()
    print(f"{'Issue Type':<20} {'Pred':<8} {'GT':<8} {'TP':<6} {'FP':<6} {'FN':<6} {'Precision':<12} {'Recall':<12} {'F1':<10}")
    print("-" * 100)

    for result in results:
        print(f"{result['issue_type']:<20} {result['predicted_rows']:<8} {result['ground_truth_rows']:<8} "
              f"{result['true_positives']:<6} {result['false_positives']:<6} {result['false_negatives']:<6} "
              f"{result['precision']:<12} {result['recall']:<12} {result['f1']:<10}")

    print("-" * 100)
    overall = eval_results["overall"]
    print(f"{'OVERALL':<20} {overall['total_predicted_rows']:<8} {overall['total_ground_truth_rows']:<8} "
          f"{overall['true_positives']:<6} {overall['false_positives']:<6} {overall['false_negatives']:<6} "
          f"{overall['precision']:<12} {overall['recall']:<12} {overall['f1']:<10}")
    print("=" * 100)
    print()
    print(f"Results saved to: eval_results.json")


if __name__ == "__main__":
    evaluate()
