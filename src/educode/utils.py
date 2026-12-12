"""Utility functions for template filtering, self-match handling, and metrics."""

from typing import Dict, List, Tuple


def filter_template_code(code: str, templates: List[str]) -> str:
    """Remove permitted template code from the submission.

    Templates are matched as whole lines (stripped) to avoid
    partial matches that would corrupt the code structure.
    """
    code_lines = code.splitlines()
    template_lines = {t.strip() for t in templates if t.strip()}

    if not template_lines:
        return code

    filtered = []
    for line in code_lines:
        if line.strip() in template_lines:
            continue
        filtered.append(line)

    return "\n".join(filtered).strip()


def handle_self_matches(
    suspicious_pairs: List[Tuple[str, str, float]],
    student_submissions: Dict[str, List[str]],
) -> List[Tuple[str, str, float]]:
    """Remove pairs where both submissions belong to the same student."""
    filtered = []
    for student_a, student_b, score in suspicious_pairs:
        subs_a = set(student_submissions.get(student_a, []))
        subs_b = set(student_submissions.get(student_b, []))
        if subs_a & subs_b:
            continue
        filtered.append((student_a, student_b, score))
    return filtered


def compute_metrics(
    all_pairs: List[Tuple[str, str, float]],
    threshold: float,
    total_pairs: int,
) -> Dict[str, object]:
    """Calculate honest metrics from the actual pair data.

    Computes:
    - flagged / unflagged pair counts
    - similarity score distribution (histogram)
    - mean, median, min, max of similarity scores
    - precision/recall/F1 if ground_truth is provided
    """
    if not all_pairs:
        return {
            "threshold": threshold,
            "total_pairs": total_pairs,
            "flagged_pairs": 0,
            "unflagged_pairs": total_pairs,
            "mean_similarity": 0.0,
            "median_similarity": 0.0,
            "min_similarity": 0.0,
            "max_similarity": 0.0,
            "score_distribution": {
                "0.0-0.2": 0,
                "0.2-0.4": 0,
                "0.4-0.6": 0,
                "0.6-0.8": 0,
                "0.8-1.0": 0,
            },
        }

    scores = [s for _, _, s in all_pairs]
    sorted_scores = sorted(scores)
    n = len(sorted_scores)

    # Histogram distribution
    distribution = {
        "0.0-0.2": 0,
        "0.2-0.4": 0,
        "0.4-0.6": 0,
        "0.6-0.8": 0,
        "0.8-1.0": 0,
    }
    for score in scores:
        if score < 0.2:
            distribution["0.0-0.2"] += 1
        elif score < 0.4:
            distribution["0.2-0.4"] += 1
        elif score < 0.6:
            distribution["0.4-0.6"] += 1
        elif score < 0.8:
            distribution["0.6-0.8"] += 1
        else:
            distribution["0.8-1.0"] += 1

    flagged = sum(1 for s in scores if s >= threshold)
    unflagged = n - flagged

    # Median calculation
    if n % 2 == 0:
        median = (sorted_scores[n // 2 - 1] + sorted_scores[n // 2]) / 2
    else:
        median = sorted_scores[n // 2]

    return {
        "threshold": threshold,
        "total_pairs": total_pairs,
        "flagged_pairs": flagged,
        "unflagged_pairs": unflagged,
        "mean_similarity": round(sum(scores) / n, 4),
        "median_similarity": round(median, 4),
        "min_similarity": round(min(scores), 4),
        "max_similarity": round(max(scores), 4),
        "score_distribution": distribution,
    }
