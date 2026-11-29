"""Profiling utilities for EduCode Analyzer.

Provides cProfile and tracemalloc-based profiling for the analysis pipeline.
Generates synthetic datasets and measures wall time and peak memory usage.
"""

import cProfile
import io
import json
import pstats
import random
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from educode.analyzer import (
    compute_pairwise_jaccard,
    compute_pairwise_jaccard_with_evidence,
)
from educode.models import AIDeclaration, Submission

# Sample code templates for synthetic data generation
_SAMPLE_CODES = [
    """def calculate_sum(a, b):
    result = a + b
    return result

def calculate_product(a, b):
    result = a * b
    return result

def main():
    x = 10
    y = 20
    print(calculate_sum(x, y))
    print(calculate_product(x, y))

if __name__ == "__main__":
    main()""",
    """def find_max(numbers):
    max_val = numbers[0]
    for num in numbers:
        if num > max_val:
            max_val = num
    return max_val

def find_min(numbers):
    min_val = numbers[0]
    for num in numbers:
        if num < min_val:
            min_val = num
    return min_val

def main():
    data = [3, 1, 4, 1, 5, 9, 2, 6]
    print(find_max(data))
    print(find_min(data))

if __name__ == "__main__":
    main()""",
    """def fibonacci(n):
    if n <= 1:
        return n
    return fibonacci(n - 1) + fibonacci(n - 2)

def main():
    for i in range(10):
        print(fibonacci(i))

if __name__ == "__main__":
    main()""",
    """def bubble_sort(arr):
    n = len(arr)
    for i in range(n):
        for j in range(0, n - i - 1):
            if arr[j] > arr[j + 1]:
                arr[j], arr[j + 1] = arr[j + 1], arr[j]
    return arr

def main():
    data = [64, 34, 25, 12, 22, 11, 90]
    sorted_data = bubble_sort(data)
    print(sorted_data)

if __name__ == "__main__":
    main()""",
    """class Student:
    def __init__(self, name, grade):
        self.name = name
        self.grade = grade

    def is_passing(self):
        return self.grade >= 60

    def get_grade(self):
        return self.grade

def main():
    s1 = Student("Alice", 85)
    s2 = Student("Bob", 45)
    print(s1.name, s1.is_passing())
    print(s2.name, s2.is_passing())

if __name__ == "__main__":
    main()""",
]


def _generate_synthetic_submissions(
    count: int, seed: int = 42
) -> List[Submission]:
    """Generate synthetic submissions for profiling."""
    random.seed(seed)
    submissions = []
    base_time = datetime(2026, 1, 15, 10, 0, 0, tzinfo=timezone.utc)

    for i in range(count):
        code = random.choice(_SAMPLE_CODES)
        # Add some random variation
        if random.random() < 0.3:
            code += "\n# comment added\n"
        if random.random() < 0.2:
            code += f"\n# sub_{i}\n"

        submissions.append(
            Submission(
                submission_id=f"sub_{i:04d}",
                student_id=f"student_{i % max(count // 5, 3)}",
                timestamp=base_time,
                code=code,
                ai_declaration=AIDeclaration(used=random.choice([True, False])),
            )
        )
    return submissions


def profile_jaccard_analysis(
    submissions: List[Submission], top_k: int = 10
) -> Dict[str, Any]:
    """Profile Jaccard pairwise analysis with cProfile and tracemalloc.

    Returns a dict with timing, memory, and profiling results.
    """
    tracemalloc.start()
    profiler = cProfile.Profile()

    profiler.enable()
    start_time = datetime.now(timezone.utc)

    pairs = compute_pairwise_jaccard(submissions, top_k=top_k)

    end_time = datetime.now(timezone.utc)
    profiler.disable()

    current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Format profile stats
    stream = io.StringIO()
    stats = pstats.Stats(profiler, stream=stream)
    stats.sort_stats("cumulative")
    stats.print_stats(10)

    return {
        "wall_time_ms": (end_time - start_time).total_seconds() * 1000,
        "peak_memory_mb": peak_mem / (1024 * 1024),
        "pairs_found": len(pairs),
        "top_profile": stream.getvalue()[:1000],
    }


def profile_evidence_analysis(
    submissions: List[Submission], top_k: int = 10
) -> Dict[str, Any]:
    """Profile Jaccard analysis with evidence tracking."""
    tracemalloc.start()
    profiler = cProfile.Profile()

    profiler.enable()
    start_time = datetime.now(timezone.utc)

    pairs = compute_pairwise_jaccard_with_evidence(submissions, top_k=top_k)

    end_time = datetime.now(timezone.utc)
    profiler.disable()

    current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    stream = io.StringIO()
    stats = pstats.Stats(profiler, stream=stream)
    stats.sort_stats("cumulative")
    stats.print_stats(10)

    total_evidence = sum(len(p[3]) for p in pairs)

    return {
        "wall_time_ms": (end_time - start_time).total_seconds() * 1000,
        "peak_memory_mb": peak_mem / (1024 * 1024),
        "pairs_found": len(pairs),
        "total_evidence_items": total_evidence,
        "top_profile": stream.getvalue()[:1000],
    }


def _clear_caches() -> None:
    """Clear LRU caches to avoid skewing profiling results."""
    from educode.analyzer import JaccardAnalyzer
    from educode.ast_normalizer import normalize_code
    from educode.ast_parser import parse_code_cached
    from educode.tokenizer import CodeTokenizer

    normalize_code.cache_clear()
    parse_code_cached.cache_clear()
    JaccardAnalyzer._extract_line_pattern.cache_clear()
    CodeTokenizer.tokenize.cache_clear()


def run_full_profile(sizes: List[int] = None) -> Dict[int, Dict[str, Any]]:
    """Run profiling for multiple dataset sizes.

    Default sizes: 100, 1000, 5000.
    """
    if sizes is None:
        sizes = [100, 1000, 5000]

    results: Dict[int, Dict[str, Any]] = {}

    for size in sizes:
        print(f"Generating {size} synthetic submissions...")
        submissions = _generate_synthetic_submissions(size)

        print(f"Profiling Jaccard analysis ({size} submissions)...")
        _clear_caches()
        jaccard_result = profile_jaccard_analysis(submissions)
        results[size] = {"jaccard": jaccard_result}

        print(f"Profiling evidence analysis ({size} submissions)...")
        _clear_caches()
        evidence_result = profile_evidence_analysis(submissions)
        results[size]["evidence"] = evidence_result

        print(
            f"  Wall time: {jaccard_result['wall_time_ms']:.0f}ms "
            f"(Jaccard) / {evidence_result['wall_time_ms']:.0f}ms (Evidence)"
        )
        print(
            f"  Peak memory: {jaccard_result['peak_memory_mb']:.2f}MB "
            f"(Jaccard) / {evidence_result['peak_memory_mb']:.2f}MB (Evidence)"
        )

    return results


def generate_test_data(filepath: str, count: int = 100, seed: int = 42) -> None:
    """Generate a JSONL test data file with synthetic submissions.

    Useful for profiling and testing.
    """
    submissions = _generate_synthetic_submissions(count, seed)
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        for sub in submissions:
            line = {
                "submission_id": sub.submission_id,
                "student_id": sub.student_id,
                "timestamp": sub.timestamp.isoformat(),
                "code": sub.code,
                "ai_declaration": {"used": sub.ai_declaration.used},
            }
            f.write(json.dumps(line) + "\n")

    print(f"Generated {count} submissions to {filepath}")


if __name__ == "__main__":
    print("=" * 60)
    print("EduCode Analyzer - Profiling Suite")
    print("=" * 60)

    results = run_full_profile()

    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    for size, data in results.items():
        j = data["jaccard"]
        e = data["evidence"]
        print(f"\nDataset size: {size}")
        print(f"  Jaccard:    {j['wall_time_ms']:.0f}ms, {j['peak_memory_mb']:.2f}MB")
        print(
            f"  Evidence:   {e['wall_time_ms']:.0f}ms, {e['peak_memory_mb']:.2f}MB"
        )
