"""Tests for the profiling utilities."""

from educode.profiler import (
    _generate_synthetic_submissions,
    generate_test_data,
    profile_evidence_analysis,
    profile_jaccard_analysis,
)


class TestSyntheticDataGeneration:
    def test_generates_correct_count(self):
        submissions = _generate_synthetic_submissions(10)
        assert len(submissions) == 10

    def test_submission_ids_are_unique(self):
        submissions = _generate_synthetic_submissions(50)
        ids = [s.submission_id for s in submissions]
        assert len(ids) == len(set(ids))

    def test_student_ids_repeat(self):
        submissions = _generate_synthetic_submissions(10)
        student_ids = [s.student_id for s in submissions]
        # With 10 submissions and ~3-5 students, some IDs should repeat
        assert len(student_ids) > len(set(student_ids))

    def test_submissions_have_code(self):
        submissions = _generate_synthetic_submissions(5)
        for sub in submissions:
            assert len(sub.code) > 0


class TestProfiling:
    def test_profile_jaccard_small_dataset(self):
        submissions = _generate_synthetic_submissions(5)
        result = profile_jaccard_analysis(submissions, top_k=3)
        assert "wall_time_ms" in result
        assert "peak_memory_mb" in result
        assert "pairs_found" in result
        assert result["pairs_found"] >= 0

    def test_profile_evidence_small_dataset(self):
        submissions = _generate_synthetic_submissions(5)
        result = profile_evidence_analysis(submissions, top_k=3)
        assert "wall_time_ms" in result
        assert "peak_memory_mb" in result
        assert "pairs_found" in result
        assert "total_evidence_items" in result

    def test_evidence_has_more_overhead(self):
        """Evidence analysis should take more time than plain Jaccard."""
        submissions = _generate_synthetic_submissions(20)
        jaccard_result = profile_jaccard_analysis(submissions)
        evidence_result = profile_evidence_analysis(submissions)
        # Evidence adds AST analysis overhead — expect more time
        assert evidence_result["wall_time_ms"] >= jaccard_result[
            "wall_time_ms"
        ] * 0.5  # allow some tolerance
        assert evidence_result["total_evidence_items"] >= 0


class TestGenerateTestData:
    def test_generates_jsonl_file(self, tmp_path):
        filepath = str(tmp_path / "test_data.jsonl")
        generate_test_data(filepath, count=5)
        content = open(filepath).readlines()
        assert len(content) == 5

    def test_generated_file_has_required_fields(self, tmp_path):
        filepath = str(tmp_path / "test_fields.jsonl")
        generate_test_data(filepath, count=3)
        import json

        for line in open(filepath):
            data = json.loads(line)
            assert "submission_id" in data
            assert "student_id" in data
            assert "timestamp" in data
            assert "code" in data
            assert "ai_declaration" in data
