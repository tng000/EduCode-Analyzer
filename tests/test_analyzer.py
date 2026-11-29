from educode.analyzer import (
    JaccardAnalyzer,
    LengthAnalyzer,
    TemplateAnalyzer,
    compute_pairwise_jaccard,
    compute_pairwise_jaccard_with_evidence,
)
from educode.models import AIDeclaration, Assignment, Submission


class TestLengthAnalyzer:
    def setup_method(self):
        self.analyzer = LengthAnalyzer()

    def test_simple_code(self):
        submission = Submission(
            submission_id="1",
            student_id="s1",
            timestamp="2024-01-01T00:00:00Z",
            code="x = 1\ny = 2\nz = 3\n",
            ai_declaration=AIDeclaration(used=False),
        )
        report = self.analyzer.analyze(
            submission, Assignment(assignment_id="a1")
        )
        assert report.score == 3
        assert "Non-empty lines: 3" in report.rubric_feedback

    def test_empty_code(self):
        submission = Submission(
            submission_id="1",
            student_id="s1",
            timestamp="2024-01-01T00:00:00Z",
            code="",
            ai_declaration=AIDeclaration(used=False),
        )
        report = self.analyzer.analyze(
            submission, Assignment(assignment_id="a1")
        )
        assert report.score == 0

    def test_strips_blank_lines(self):
        submission = Submission(
            submission_id="1",
            student_id="s1",
            timestamp="2024-01-01T00:00:00Z",
            code="x = 1\n\n\ny = 2\n",
            ai_declaration=AIDeclaration(used=False),
        )
        report = self.analyzer.analyze(
            submission, Assignment(assignment_id="a1")
        )
        assert report.score == 2


class TestTemplateAnalyzer:
    def setup_method(self):
        self.analyzer = TemplateAnalyzer()

    def test_no_template_match(self):
        submission = Submission(
            submission_id="1",
            student_id="s1",
            timestamp="2024-01-01T00:00:00Z",
            code="x = 1\n",
            ai_declaration=AIDeclaration(used=False),
        )
        context = Assignment(
            assignment_id="a1", permitted_templates=["template_a"]
        )
        report = self.analyzer.analyze(submission, context)
        assert report.similarity == 0.0
        assert len(report.evidence) == 0

    def test_template_match(self):
        submission = Submission(
            submission_id="1",
            student_id="s1",
            timestamp="2024-01-01T00:00:00Z",
            code="template_a\nx = 1\n",
            ai_declaration=AIDeclaration(used=False),
        )
        context = Assignment(
            assignment_id="a1", permitted_templates=["template_a"]
        )
        report = self.analyzer.analyze(submission, context)
        assert report.similarity == 1.0
        assert len(report.evidence) == 1
        assert report.evidence[0]["type"] == "template_match"


class TestJaccardAnalyzer:
    def setup_method(self):
        self.analyzer = JaccardAnalyzer()

    def test_identical_code(self):
        submission = Submission(
            submission_id="1",
            student_id="s1",
            timestamp="2024-01-01T00:00:00Z",
            code="def foo():\n    return 42\n",
            ai_declaration=AIDeclaration(used=False),
        )
        sim = self.analyzer.analyze_pair(submission, submission)
        assert sim == 1.0

    def test_different_code(self):
        sub1 = Submission(
            submission_id="1",
            student_id="s1",
            timestamp="2024-01-01T00:00:00Z",
            code="def foo():\n    return 42\n",
            ai_declaration=AIDeclaration(used=False),
        )
        sub2 = Submission(
            submission_id="2",
            student_id="s2",
            timestamp="2024-01-01T00:00:00Z",
            code="def bar():\n    return 99\n",
            ai_declaration=AIDeclaration(used=False),
        )
        sim = self.analyzer.analyze_pair(sub1, sub2)
        assert sim is not None
        assert sim < 1.0

    def test_empty_code(self):
        sub1 = Submission(
            submission_id="1",
            student_id="s1",
            timestamp="2024-01-01T00:00:00Z",
            code="",
            ai_declaration=AIDeclaration(used=False),
        )
        sub2 = Submission(
            submission_id="2",
            student_id="s2",
            timestamp="2024-01-01T00:00:00Z",
            code="",
            ai_declaration=AIDeclaration(used=False),
        )
        sim = self.analyzer.analyze_pair(sub1, sub2)
        assert sim is None


class TestComputePairwiseJaccard:
    def test_no_duplicates(self):
        submissions = [
            Submission(
                submission_id="1",
                student_id="s1",
                timestamp="2024-01-01T00:00:00Z",
                code="def foo():\n    x = 1\n    return x\n",
                ai_declaration=AIDeclaration(used=False),
            ),
            Submission(
                submission_id="2",
                student_id="s2",
                timestamp="2024-01-01T00:00:00Z",
                code="def bar():\n    x = 1\n    return x\n",
                ai_declaration=AIDeclaration(used=False),
            ),
        ]
        pairs = compute_pairwise_jaccard(submissions, top_k=10)
        assert len(pairs) == 1
        assert pairs[0][0] == "s1"
        assert pairs[0][1] == "s2"

    def test_top_k_limit(self):
        submissions = [
            Submission(
                submission_id=str(i),
                student_id=f"s{i}",
                timestamp="2024-01-01T00:00:00Z",
                code=f"x = {i}\n",
                ai_declaration=AIDeclaration(used=False),
            )
            for i in range(10)
        ]
        pairs = compute_pairwise_jaccard(submissions, top_k=5)
        assert len(pairs) <= 5

    def test_same_student_not_included(self):
        submissions = [
            Submission(
                submission_id="1",
                student_id="s1",
                timestamp="2024-01-01T00:00:00Z",
                code="def foo():\n    return 1\n",
                ai_declaration=AIDeclaration(used=False),
            ),
            Submission(
                submission_id="2",
                student_id="s1",
                timestamp="2024-01-01T00:01:00Z",
                code="def foo():\n    return 1\n",
                ai_declaration=AIDeclaration(used=False),
            ),
            Submission(
                submission_id="3",
                student_id="s2",
                timestamp="2024-01-01T00:02:00Z",
                code="def bar():\n    return 2\n",
                ai_declaration=AIDeclaration(used=False),
            ),
        ]
        pairs = compute_pairwise_jaccard(submissions, top_k=10)
        assert len(pairs) == 1
        pair_students = {pairs[0][0], pairs[0][1]}
        assert pair_students == {"s1", "s2"}

    def test_no_duplicate_pairs(self):
        submissions = [
            Submission(
                submission_id="1",
                student_id="s1",
                timestamp="2024-01-01T00:00:00Z",
                code="def foo():\n    return 1\n",
                ai_declaration=AIDeclaration(used=False),
            ),
            Submission(
                submission_id="2",
                student_id="s2",
                timestamp="2024-01-01T00:01:00Z",
                code="def foo():\n    return 1\n",
                ai_declaration=AIDeclaration(used=False),
            ),
            Submission(
                submission_id="3",
                student_id="s3",
                timestamp="2024-01-01T00:02:00Z",
                code="def bar():\n    return 2\n",
                ai_declaration=AIDeclaration(used=False),
            ),
        ]
        pairs = compute_pairwise_jaccard(submissions, top_k=10)
        student_ids_in_pairs = set()
        for sid1, sid2, _ in pairs:
            pair_key = tuple(sorted((sid1, sid2)))
            assert pair_key not in student_ids_in_pairs
            student_ids_in_pairs.add(pair_key)

    def test_max_similarity_kept(self):
        submissions = [
            Submission(
                submission_id="1",
                student_id="s1",
                timestamp="2024-01-01T00:00:00Z",
                code="def foo():\n    return 1\n",
                ai_declaration=AIDeclaration(used=False),
            ),
            Submission(
                submission_id="2",
                student_id="s1",
                timestamp="2024-01-01T00:01:00Z",
                code="def foo():\n    return 1\n",
                ai_declaration=AIDeclaration(used=False),
            ),
            Submission(
                submission_id="3",
                student_id="s2",
                timestamp="2024-01-01T00:02:00Z",
                code="def foo():\n    return 1\n",
                ai_declaration=AIDeclaration(used=False),
            ),
        ]
        pairs = compute_pairwise_jaccard(submissions, top_k=10)
        assert len(pairs) == 1
        assert pairs[0][2] == 1.0


class TestTemplateAnalyzerEvidence:
    def setup_method(self):
        self.analyzer = TemplateAnalyzer()

    def test_template_evidence_includes_line_number(self):
        submission = Submission(
            submission_id="1",
            student_id="s1",
            timestamp="2024-01-01T00:00:00Z",
            code="# header\ntemplate_a\nx = 1\n",
            ai_declaration=AIDeclaration(used=False),
        )
        context = Assignment(
            assignment_id="a1", permitted_templates=["template_a"]
        )
        report = self.analyzer.analyze(submission, context)
        assert report.similarity == 1.0
        assert len(report.evidence) == 1
        assert report.evidence[0]["type"] == "template_match"
        assert "line" in report.evidence[0]
        assert report.evidence[0]["line"] == 2

    def test_template_evidence_first_line(self):
        submission = Submission(
            submission_id="1",
            student_id="s1",
            timestamp="2024-01-01T00:00:00Z",
            code="template_a\nx = 1\n",
            ai_declaration=AIDeclaration(used=False),
        )
        context = Assignment(
            assignment_id="a1", permitted_templates=["template_a"]
        )
        report = self.analyzer.analyze(submission, context)
        assert report.evidence[0]["line"] == 1

    def test_template_no_match_no_evidence(self):
        submission = Submission(
            submission_id="1",
            student_id="s1",
            timestamp="2024-01-01T00:00:00Z",
            code="x = 1\n",
            ai_declaration=AIDeclaration(used=False),
        )
        context = Assignment(
            assignment_id="a1", permitted_templates=["template_a"]
        )
        report = self.analyzer.analyze(submission, context)
        assert report.similarity == 0.0
        assert len(report.evidence) == 0


class TestJaccardEvidence:
    def setup_method(self):
        self.analyzer = JaccardAnalyzer()

    def test_identical_code_returns_evidence(self):
        submission = Submission(
            submission_id="1",
            student_id="s1",
            timestamp="2024-01-01T00:00:00Z",
            code="def foo():\n    return 42\n",
            ai_declaration=AIDeclaration(used=False),
        )
        result = self.analyzer.analyze_pair_with_evidence(
            submission, submission
        )
        assert result is not None
        sim, evidence = result
        assert sim == 1.0
        assert len(evidence) > 0
        for ev in evidence:
            assert "line_a" in ev
            assert "line_b" in ev
            assert "shared_tokens" in ev

    def test_different_code_returns_evidence(self):
        sub1 = Submission(
            submission_id="1",
            student_id="s1",
            timestamp="2024-01-01T00:00:00Z",
            code="def foo():\n    return 42\n",
            ai_declaration=AIDeclaration(used=False),
        )
        sub2 = Submission(
            submission_id="2",
            student_id="s2",
            timestamp="2024-01-01T00:00:00Z",
            code="def bar():\n    return 99\n",
            ai_declaration=AIDeclaration(used=False),
        )
        result = self.analyzer.analyze_pair_with_evidence(sub1, sub2)
        assert result is not None
        sim, evidence = result
        assert sim is not None
        assert sim < 1.0

    def test_empty_code_returns_none(self):
        sub1 = Submission(
            submission_id="1",
            student_id="s1",
            timestamp="2024-01-01T00:00:00Z",
            code="",
            ai_declaration=AIDeclaration(used=False),
        )
        sub2 = Submission(
            submission_id="2",
            student_id="s2",
            timestamp="2024-01-01T00:00:00Z",
            code="",
            ai_declaration=AIDeclaration(used=False),
        )
        result = self.analyzer.analyze_pair_with_evidence(sub1, sub2)
        assert result is None


class TestComputePairwiseJaccardWithEvidence:
    def test_returns_evidence_for_pairs(self):
        submissions = [
            Submission(
                submission_id="1",
                student_id="s1",
                timestamp="2024-01-01T00:00:00Z",
                code="def foo():\n    x = 1\n    return x\n",
                ai_declaration=AIDeclaration(used=False),
            ),
            Submission(
                submission_id="2",
                student_id="s2",
                timestamp="2024-01-01T00:00:00Z",
                code="def bar():\n    x = 1\n    return x\n",
                ai_declaration=AIDeclaration(used=False),
            ),
        ]
        pairs = compute_pairwise_jaccard_with_evidence(
            submissions, top_k=10
        )
        assert len(pairs) == 1
        student_a, student_b, sim, evidence = pairs[0]
        assert student_a == "s1"
        assert student_b == "s2"
        assert sim > 0.0
        assert isinstance(evidence, list)

    def test_evidence_has_line_numbers(self):
        submissions = [
            Submission(
                submission_id="1",
                student_id="s1",
                timestamp="2024-01-01T00:00:00Z",
                code="def foo():\n    return 42\n",
                ai_declaration=AIDeclaration(used=False),
            ),
            Submission(
                submission_id="2",
                student_id="s2",
                timestamp="2024-01-01T00:00:00Z",
                code="def bar():\n    return 42\n",
                ai_declaration=AIDeclaration(used=False),
            ),
        ]
        pairs = compute_pairwise_jaccard_with_evidence(
            submissions, top_k=10
        )
        assert len(pairs) == 1
        _, _, _, evidence = pairs[0]
        for ev in evidence:
            assert "line_a" in ev
            assert "line_b" in ev
            assert isinstance(ev["line_a"], int)
            assert isinstance(ev["line_b"], int)
