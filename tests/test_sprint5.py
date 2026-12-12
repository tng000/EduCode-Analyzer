import io
import json
import tempfile
from datetime import datetime
from typing import List

import pytest

from educode.analyzer import (
    JaccardAnalyzer,
    TemplateAnalyzer,
    compute_pairwise_jaccard_with_evidence,
)
from educode.ast_normalizer import normalize_code
from educode.ast_parser import ASTParser, parse_code
from educode.ingestion import IngestionService, validate_and_parse
from educode.models import AIDeclaration, Assignment, Submission
from educode.utils import (
    compute_metrics,
    filter_template_code,
    handle_self_matches,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_submission(
    student_id: str,
    code: str,
    submission_id: str = "1",
    ai_used: bool = False,
) -> Submission:
    return Submission(
        submission_id=submission_id,
        student_id=student_id,
        timestamp=datetime(2024, 3, 15, 10, 0, 0),
        code=code,
        ai_declaration=AIDeclaration(used=ai_used),
    )


def _make_jsonl(lines: List[str]) -> str:
    """Create a temporary JSONL file from raw strings."""
    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".jsonl", delete=False, encoding="utf-8"
    )
    for line in lines:
        tmp.write(line + "\n")
    tmp.close()
    return tmp.name


# ---------------------------------------------------------------------------
# Task #21 — Identical code
# ---------------------------------------------------------------------------

class TestIdenticalCode:
    """Identical submissions from different students should be flagged."""

    def test_identical_code_high_similarity(self):
        sub1 = _make_submission(
            "alice",
            "def foo():\n    return 42\n",
        )
        sub2 = _make_submission(
            "bob",
            "def foo():\n    return 42\n",
        )
        analyzer = JaccardAnalyzer()
        sim = analyzer.analyze_pair(sub1, sub2)
        assert sim is not None
        assert sim == 1.0

    def test_identical_code_evidence(self):
        code = "x = 1\ny = 2\nz = 3\n"
        sub1 = _make_submission("alice", code)
        sub2 = _make_submission("bob", code)
        result = JaccardAnalyzer().analyze_pair_with_evidence(sub1, sub2)
        assert result is not None
        sim, evidence = result
        assert sim == 1.0
        assert len(evidence) == 3  # every line matches


# ---------------------------------------------------------------------------
# Task #21 — Renamed variables
# ---------------------------------------------------------------------------

class TestRenamedVariables:
    """Code with renamed variables should still show structural similarity."""

    def test_variable_renaming_detected(self):
        code_a = "def foo():\n    total = 0\n    return total\n"
        code_b = "def bar():\n    sum_value = 0\n    return sum_value\n"
        sub_a = _make_submission("alice", code_a)
        sub_b = _make_submission("bob", code_b)
        analyzer = JaccardAnalyzer()
        sim = analyzer.analyze_pair(sub_a, sub_b)
        assert sim is not None
        assert sim > 0.0

    def test_ast_normalization_detects_renamed(self):
        code_a = "x = 1\ny = x + 2\n"
        code_b = "a = 1\nb = a + 2\n"
        norm_a = normalize_code(code_a)
        norm_b = normalize_code(code_b)
        parser = ASTParser()
        sim = parser.structural_similarity_normalized(norm_a, norm_b)
        assert sim is not None
        assert sim > 0.0


# ---------------------------------------------------------------------------
# Task #21 — Independent solutions
# ---------------------------------------------------------------------------

class TestIndependentSolutions:
    """Different algorithms should NOT be flagged as plagiarism."""

    def test_different_algorithms_low_similarity(self):
        code_a = "def find_max(nums):\n    return max(nums)\n"
        code_b = "def find_min(nums):\n    return min(nums)\n"
        sub_a = _make_submission("alice", code_a)
        sub_b = _make_submission("bob", code_b)
        sim = JaccardAnalyzer().analyze_pair(sub_a, sub_b)
        assert sim is not None
        assert sim < 0.5

    def test_different_functions_no_match(self):
        code_a = "def calculate_average(nums):\n    return sum(nums) / len(nums)\n"
        code_b = "def find_maximum(nums):\n    return max(nums)\n"
        sub_a = _make_submission("alice", code_a)
        sub_b = _make_submission("bob", code_b)
        sim = JaccardAnalyzer().analyze_pair(sub_a, sub_b)
        assert sim is not None
        assert sim < 0.5


# ---------------------------------------------------------------------------
# Task #21 — Allowed templates
# ---------------------------------------------------------------------------

class TestAllowedTemplates:
    """Template code should not trigger false positives."""

    def test_template_filtering_removes_code(self):
        code = "def calculate_average(numbers):\n    total = 0\n    return total"
        templates = ["def calculate_average(numbers):"]
        filtered = filter_template_code(code, templates)
        assert "def calculate_average" not in filtered
        assert "total" in filtered

    def test_template_filtering_multiple_templates(self):
        code = "HEADER\nx = 1\nFOOTER\ny = 2"
        templates = ["HEADER", "FOOTER"]
        filtered = filter_template_code(code, templates)
        assert "HEADER" not in filtered
        assert "FOOTER" not in filtered
        assert "x = 1" in filtered

    def test_template_filtering_empty_result(self):
        code = "template_only"
        templates = ["template_only"]
        filtered = filter_template_code(code, templates)
        assert filtered == ""

    def test_template_no_change_when_not_present(self):
        code = "x = 1\ny = 2"
        templates = ["not_present"]
        filtered = filter_template_code(code, templates)
        assert filtered == code

    def test_template_analyzer_detects_match(self):
        sub = _make_submission(
            "alice",
            "HEADER\ndef foo():\n    pass\n",
        )
        context = Assignment(
            assignment_id="a1",
            permitted_templates=["HEADER"],
        )
        report = TemplateAnalyzer().analyze(sub, context)
        assert report.similarity == 1.0
        assert len(report.evidence) == 1

    def test_template_analyzer_no_match(self):
        sub = _make_submission("alice", "x = 1\n")
        context = Assignment(
            assignment_id="a1",
            permitted_templates=["HEADER"],
        )
        report = TemplateAnalyzer().analyze(sub, context)
        assert report.similarity == 0.0


# ---------------------------------------------------------------------------
# Task #21 — Empty input
# ---------------------------------------------------------------------------

class TestEmptyInput:
    """Empty code should be handled gracefully."""

    def test_empty_code_similarity_is_none(self):
        sub1 = _make_submission("alice", "")
        sub2 = _make_submission("bob", "")
        sim = JaccardAnalyzer().analyze_pair(sub1, sub2)
        assert sim is None

    def test_empty_code_evidence_returns_none(self):
        sub1 = _make_submission("alice", "")
        sub2 = _make_submission("bob", "")
        result = JaccardAnalyzer().analyze_pair_with_evidence(sub1, sub2)
        assert result is None

    def test_empty_code_ast_parse(self):
        report = parse_code("")
        assert report.has_syntax_error is False
        assert report.num_nodes == 0

    def test_whitespace_only_code(self):
        report = parse_code("   \n  \n  ")
        assert report.has_syntax_error is False
        assert report.num_nodes == 0

    def test_empty_submission_in_pipeline(self):
        jsonl_path = _make_jsonl([
            json.dumps({
                "submission_id": "1",
                "student_id": "alice",
                "timestamp": "2024-03-15T10:00:00Z",
                "code": "",
                "ai_declaration": {"used": False},
            })
        ])
        service = IngestionService()
        service.process_file(jsonl_path)
        assert len(service.accepted) == 1
        assert service.accepted[0].code == ""


# ---------------------------------------------------------------------------
# Task #21 — SyntaxError
# ---------------------------------------------------------------------------

class TestSyntaxError:
    """Code with syntax errors should be handled gracefully."""

    def test_syntax_error_parsed(self):
        report = parse_code("def foo(\n    return\n")
        assert report.has_syntax_error is True
        assert report.error is not None
        assert report.error.code == "SYNTAX_ERROR"

    def test_syntax_error_in_pipeline(self):
        jsonl_path = _make_jsonl([
            json.dumps({
                "submission_id": "1",
                "student_id": "alice",
                "timestamp": "2024-03-15T10:00:00Z",
                "code": "def foo(\n    return\n",
                "ai_declaration": {"used": False},
            })
        ])
        service = IngestionService()
        service.process_file(jsonl_path)
        assert len(service.accepted) == 1
        assert len(service.errors) == 0  # syntax errors don't block ingestion

    def test_syntax_error_ast_similarity(self):
        parser = ASTParser()
        sim = parser.structural_similarity("def foo(\n", "valid code\n")
        assert sim is not None

    def test_syntax_error_normalization(self):
        normalized = normalize_code("def foo(\n    return\n")
        assert isinstance(normalized, str)
        assert len(normalized) > 0


# ---------------------------------------------------------------------------
# Task #21 — Self-match handling
# ---------------------------------------------------------------------------

class TestSelfMatchHandling:
    """Multiple submissions from the same student should not be flagged."""

    def test_self_match_filtered(self):
        sub_v1 = _make_submission("alice", "x = 1\n", submission_id="v1")
        sub_v2 = _make_submission("alice", "x = 1\n", submission_id="v2")
        sub_other = _make_submission("bob", "x = 1\n", submission_id="v3")

        student_subs = {
            "alice": ["v1", "v2"],
            "bob": ["v3"],
        }

        pairs = [
            ("alice", "alice", 1.0),  # same student, same sub_id conflict
            ("alice", "bob", 1.0),
        ]
        filtered = handle_self_matches(pairs, student_subs)

        # The ("alice", "alice") pair should be filtered out
        student_ids_in_filtered = {
            (p[0], p[1]) for p in filtered
        }
        assert ("alice", "alice") not in student_ids_in_filtered

    def test_self_match_different_submissions(self):
        student_subs = {
            "alice": ["v1", "v2", "v3"],
        }

        pairs = [
            ("alice", "alice", 0.9),
            ("alice", "alice", 0.7),
        ]
        filtered = handle_self_matches(pairs, student_subs)
        assert len(filtered) == 0

    def test_cross_student_pairs_preserved(self):
        student_subs = {
            "alice": ["v1", "v2"],
            "bob": ["v3"],
        }

        pairs = [
            ("alice", "bob", 0.8),
        ]
        filtered = handle_self_matches(pairs, student_subs)
        assert len(filtered) == 1
        assert filtered[0] == ("alice", "bob", 0.8)


# ---------------------------------------------------------------------------
# Task #21 — compute_pairwise_jaccard_with_evidence self-match
# ---------------------------------------------------------------------------

class TestPairwiseEvidenceSelfMatch:
    """Verify that pairwise computation skips same-student pairs."""

    def test_same_student_skipped_in_pairwise(self):
        submissions = [
            _make_submission("alice", "x = 1\ny = 2\n", submission_id="1"),
            _make_submission("alice", "x = 1\ny = 2\n", submission_id="2"),
            _make_submission("bob", "x = 1\ny = 2\n", submission_id="3"),
        ]
        pairs = compute_pairwise_jaccard_with_evidence(submissions, top_k=10)
        # Only (alice, bob) pair should appear
        assert len(pairs) == 1
        pair_students = {pairs[0][0], pairs[0][1]}
        assert pair_students == {"alice", "bob"}


# ---------------------------------------------------------------------------
# Task #18 — Metrics calculation
# ---------------------------------------------------------------------------

class TestMetricsCalculation:
    """Test that confusion matrix metrics are computed correctly."""

    def test_metrics_computed(self):
        pairs = [
            ("alice", "bob", 1.0),
            ("charlie", "frank", 0.5),
        ]
        metrics = compute_metrics(pairs, threshold=0.5, total_pairs=2)
        assert "threshold" in metrics
        assert "total_pairs" in metrics
        assert "flagged_pairs" in metrics
        assert "unflagged_pairs" in metrics
        assert "mean_similarity" in metrics
        assert "median_similarity" in metrics
        assert "min_similarity" in metrics
        assert "max_similarity" in metrics
        assert "score_distribution" in metrics

    def test_metrics_flagged_count(self):
        pairs = [
            ("alice", "bob", 1.0),
            ("charlie", "frank", 0.6),
        ]
        metrics = compute_metrics(pairs, threshold=0.5, total_pairs=2)
        assert metrics["flagged_pairs"] == 2
        assert metrics["unflagged_pairs"] == 0
        assert metrics["mean_similarity"] == 0.8
        assert metrics["max_similarity"] == 1.0
        assert metrics["min_similarity"] == 0.6

    def test_metrics_distribution(self):
        pairs = [
            ("alice", "bob", 1.0),
            ("diana", "eve", 0.8),
        ]
        metrics = compute_metrics(pairs, threshold=0.5, total_pairs=2)
        assert metrics["flagged_pairs"] == 2
        dist = metrics["score_distribution"]
        assert dist["0.8-1.0"] == 2
        assert dist["0.0-0.2"] == 0

    def test_metrics_high_threshold_all_unflagged(self):
        pairs = [
            ("alice", "bob", 0.8),
        ]
        metrics = compute_metrics(pairs, threshold=1.0, total_pairs=1)
        # At threshold 1.0, alice-bob (0.8) is not flagged
        assert metrics["flagged_pairs"] == 0
        assert metrics["unflagged_pairs"] == 1
        assert metrics["mean_similarity"] == 0.8

    def test_metrics_empty_pairs(self):
        metrics = compute_metrics([], threshold=0.5, total_pairs=0)
        assert metrics["flagged_pairs"] == 0
        assert metrics["unflagged_pairs"] == 0
        assert metrics["mean_similarity"] == 0.0
        assert metrics["score_distribution"]["0.8-1.0"] == 0

    def test_metrics_median_calculation(self):
        pairs = [
            ("a", "b", 0.3),
            ("c", "d", 0.5),
            ("e", "f", 0.7),
        ]
        metrics = compute_metrics(pairs, threshold=0.5, total_pairs=3)
        assert metrics["median_similarity"] == 0.5

    def test_metrics_median_even_count(self):
        pairs = [
            ("a", "b", 0.2),
            ("c", "d", 0.4),
            ("e", "f", 0.6),
            ("g", "h", 0.8),
        ]
        metrics = compute_metrics(pairs, threshold=0.5, total_pairs=4)
        # Median of [0.2, 0.4, 0.6, 0.8] = (0.4 + 0.6) / 2 = 0.5
        assert metrics["median_similarity"] == 0.5


# ---------------------------------------------------------------------------
# Task #19 — CSV export
# ---------------------------------------------------------------------------

class TestCSVExport:
    """Test that filtered results can be exported as CSV."""

    def test_csv_buffer_created(self):
        import pandas as pd

        pairs = [
            ("alice", "bob", 0.9),
            ("charlie", "frank", 0.6),
        ]
        normalized_sims = {("alice", "bob"): 0.85, ("charlie", "frank"): 0.55}

        csv_buffer = io.StringIO()
        export_df = pd.DataFrame([
            {
                "Student A": a,
                "Student B": b,
                "Token Similarity": round(s, 4),
                "AST Similarity (norm)": round(
                    normalized_sims.get((a, b), 0.0), 4
                ),
            }
            for a, b, s in pairs
        ])
        export_df.to_csv(csv_buffer, index=False)
        csv_buffer.seek(0)

        df = pd.read_csv(csv_buffer)
        assert len(df) == 2
        assert list(df.columns) == [
            "Student A", "Student B",
            "Token Similarity", "AST Similarity (norm)",
        ]

    def test_csv_empty_results(self):
        import pandas as pd

        csv_buffer = io.StringIO()
        # Empty DataFrame should still produce valid (but empty) CSV
        export_df = pd.DataFrame(columns=[
            "Student A", "Student B",
            "Token Similarity", "AST Similarity (norm)",
        ])
        export_df.to_csv(csv_buffer, index=False)
        csv_buffer.seek(0)
        assert csv_buffer.getvalue().strip() == "Student A,Student B,Token Similarity,AST Similarity (norm)"


# ---------------------------------------------------------------------------
# Integration — full pipeline with edge cases
# ---------------------------------------------------------------------------

class TestFullPipelineEdgeCases:
    """Integration tests covering the full pipeline with edge cases."""

    def test_mixed_valid_and_syntax_error(self):
        jsonl_path = _make_jsonl([
            json.dumps({
                "submission_id": "1",
                "student_id": "alice",
                "timestamp": "2024-03-15T10:00:00Z",
                "code": "x = 1\ny = 2\n",
                "ai_declaration": {"used": False},
            }),
            json.dumps({
                "submission_id": "2",
                "student_id": "bob",
                "timestamp": "2024-03-15T10:01:00Z",
                "code": "def foo(\n    return\n",
                "ai_declaration": {"used": False},
            }),
        ])
        service = IngestionService()
        service.process_file(jsonl_path)
        assert len(service.accepted) == 2
        assert len(service.errors) == 0

    def test_all_empty_submissions(self):
        jsonl_path = _make_jsonl([
            json.dumps({
                "submission_id": "1",
                "student_id": "alice",
                "timestamp": "2024-03-15T10:00:00Z",
                "code": "",
                "ai_declaration": {"used": False},
            }),
            json.dumps({
                "submission_id": "2",
                "student_id": "bob",
                "timestamp": "2024-03-15T10:01:00Z",
                "code": "",
                "ai_declaration": {"used": False},
            }),
        ])
        service = IngestionService()
        service.process_file(jsonl_path)
        assert len(service.accepted) == 2
        pairs = compute_pairwise_jaccard_with_evidence(service.accepted)
        # Empty code returns None similarity, so no pairs
        assert len(pairs) == 0

    def test_single_submission(self):
        jsonl_path = _make_jsonl([
            json.dumps({
                "submission_id": "1",
                "student_id": "alice",
                "timestamp": "2024-03-15T10:00:00Z",
                "code": "x = 1\n",
                "ai_declaration": {"used": False},
            }),
        ])
        service = IngestionService()
        service.process_file(jsonl_path)
        assert len(service.accepted) == 1
        pairs = compute_pairwise_jaccard_with_evidence(service.accepted)
        assert len(pairs) == 0

    def test_self_submissions_not_flagged(self):
        jsonl_path = _make_jsonl([
            json.dumps({
                "submission_id": "1",
                "student_id": "alice",
                "timestamp": "2024-03-15T10:00:00Z",
                "code": "x = 1\ny = 2\n",
                "ai_declaration": {"used": False},
            }),
            json.dumps({
                "submission_id": "2",
                "student_id": "alice",
                "timestamp": "2024-03-15T10:01:00Z",
                "code": "x = 1\ny = 2\n",
                "ai_declaration": {"used": False},
            }),
            json.dumps({
                "submission_id": "3",
                "student_id": "bob",
                "timestamp": "2024-03-15T10:02:00Z",
                "code": "x = 1\ny = 2\n",
                "ai_declaration": {"used": False},
            }),
        ])
        service = IngestionService()
        service.process_file(jsonl_path)
        assert len(service.accepted) == 3
        pairs = compute_pairwise_jaccard_with_evidence(service.accepted)
        # Only (alice, bob) should appear, not (alice, alice)
        pair_students = {
            tuple(sorted((p[0], p[1]))) for p in pairs
        }
        assert ("alice", "alice") not in pair_students
        assert ("alice", "bob") in pair_students
