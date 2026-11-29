import ast
import functools
from collections import defaultdict
from typing import Callable, Dict, List, Optional, Protocol, Set, Tuple

from educode.models import AnalysisReport, Assignment, Submission
from educode.tokenizer import CodeTokenizer


class Analyzer(Protocol):
    def analyze(
        self, submission: Submission, context: Assignment
    ) -> AnalysisReport: ...


class LengthAnalyzer:
    def __init__(self) -> None:
        self.analyzer_id = "length_analyzer"
        self.analyzer_version = "1.0.0"

    def analyze(
        self, submission: Submission, context: Assignment
    ) -> AnalysisReport:
        non_empty_lines = sum(
            1 for line in submission.code.splitlines() if line.strip()
        )
        return AnalysisReport(
            analyzer_id=self.analyzer_id,
            analyzer_version=self.analyzer_version,
            score=non_empty_lines,
            rubric_feedback=f"Non-empty lines: {non_empty_lines}",
        )


class TemplateAnalyzer:
    def __init__(self) -> None:
        self.analyzer_id = "template_analyzer"
        self.analyzer_version = "1.0.0"

    def analyze(
        self, submission: Submission, context: Assignment
    ) -> AnalysisReport:
        evidence: List[Dict[str, object]] = []
        for template in context.permitted_templates:
            idx = submission.code.find(template)
            if idx >= 0:
                line_number = submission.code[:idx].count("\n") + 1
                evidence.append({
                    "type": "template_match",
                    "template": template,
                    "line": line_number,
                })
        return AnalysisReport(
            analyzer_id=self.analyzer_id,
            analyzer_version=self.analyzer_version,
            similarity=1.0 if evidence else 0.0,
            rubric_feedback=f"Template matches found: {len(evidence)}",
            evidence=evidence,
        )


class JaccardAnalyzer:
    def __init__(self) -> None:
        self.analyzer_id = "jaccard_analyzer"
        self.analyzer_version = "1.0.0"
        self._tokenizer = CodeTokenizer()


    def _get_ngrams(self, tokens: List[str], n: int = 3) -> Set[str]:
        if len(tokens) < n:
            return set()
        return {" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}

    def analyze_pair(
        self, sub1: Submission, sub2: Submission
    ) -> Optional[float]:
        tokens1 = self._tokenizer.tokenize(sub1.code)
        tokens2 = self._tokenizer.tokenize(sub2.code)
        ngrams1 = self._get_ngrams(tokens1)
        ngrams2 = self._get_ngrams(tokens2)
        union = ngrams1 | ngrams2
        if len(union) == 0:
            return None
        return len(ngrams1 & ngrams2) / len(union)

    def analyze_pair_with_evidence(
        self, sub1: Submission, sub2: Submission
    ) -> Optional[Tuple[float, List[Dict[str, object]]]]:
        tokens1 = self._tokenizer.tokenize(sub1.code)
        tokens2 = self._tokenizer.tokenize(sub2.code)
        ngrams1 = self._get_ngrams(tokens1)
        ngrams2 = self._get_ngrams(tokens2)
        union = ngrams1 | ngrams2
        if len(union) == 0:
            return None

        intersection = ngrams1 & ngrams2
        similarity = len(intersection) / len(union)

        # Keep multi-char tokens, digits, and common operators
        intersection_tokens: Set[str] = set()
        for ngram in intersection:
            for token in ngram.split():
                if len(token) > 1 or token.isdigit() or token in "=+><":
                    intersection_tokens.add(token)

        lines1 = sub1.code.splitlines()
        lines2 = sub2.code.splitlines()

        # Build line-to-all-tokens mapping
        line_tokens1: Dict[int, Set[str]] = {}
        for line_no, line in enumerate(lines1, start=1):
            line_tokens1[line_no] = set(self._tokenizer.tokenize(line))

        line_tokens2: Dict[int, Set[str]] = {}
        for line_no, line in enumerate(lines2, start=1):
            line_tokens2[line_no] = set(self._tokenizer.tokenize(line))

        # Build line AST patterns for structural matching
        line_patterns1: Dict[int, str] = {}
        line_patterns2: Dict[int, str] = {}
        for line_no, line in enumerate(lines1, start=1):
            pattern = self._extract_line_pattern(line)
            if pattern:
                line_patterns1[line_no] = pattern
        for line_no, line in enumerate(lines2, start=1):
            pattern = self._extract_line_pattern(line)
            if pattern:
                line_patterns2[line_no] = pattern

        _EXCLUDED = frozenset([
            '=', '+', '-', '>', '<', '>=', '<=', '!=', '==',
            '!', '&', '|', '^', '~', '%', ':', ',', ';',
            '(', ')', '[', ']', '{', '}',
            'and', 'or', 'not', 'in', 'is',
            'if', 'else', 'elif', 'for', 'while',
            'def', 'return', 'import', 'from',
            'True', 'False', 'None'
        ])

        def _is_identifier(token: str) -> bool:
            if token in _EXCLUDED:
                return False
            if token.isdigit():
                return False
            if (token.startswith('"') or token.startswith("'")
                    or token.startswith('f"')):
                return False
            return True

        used_lines2: set[int] = set()
        evidence: List[Dict[str, object]] = []

        # First pass: structural matches (same AST pattern)
        for line_a in sorted(line_patterns1.keys()):
            pattern_a = line_patterns1[line_a]
            tokens_a = line_tokens1.get(line_a, set())
            best_line_b: Optional[int] = None
            best_shared: Set[str] = set()

            for line_b, pattern_b in line_patterns2.items():
                if line_b in used_lines2 or pattern_a != pattern_b:
                    continue
                tokens_b = line_tokens2.get(line_b, set())
                best_line_b = line_b
                best_shared = tokens_a & tokens_b

            if best_line_b is not None:
                evidence.append({
                    "type": "line_match",
                    "line_a": line_a,
                    "line_b": best_line_b,
                    "shared_tokens": sorted(best_shared),
                    "pattern_match": True,
                })
                used_lines2.add(best_line_b)

        # Second pass: token-based matches for remaining lines
        evidence_line_a = {e["line_a"] for e in evidence}
        remaining_lines1 = {
            ln for ln in line_tokens1 if ln not in evidence_line_a
        }
        remaining_lines2 = {
            ln for ln in line_tokens2 if ln not in used_lines2
        }

        for line_a in sorted(remaining_lines1):
            tokens_a = line_tokens1[line_a]
            best_line_b: Optional[int] = None
            best_score: float = 0.0
            best_shared: Set[str] = set()

            for line_b in remaining_lines2:
                if line_b in used_lines2:
                    continue
                tokens_b = line_tokens2[line_b]

                all_tokens_a = line_tokens1[line_a]
                all_tokens_b = line_tokens2[line_b]

                shared = tokens_a & tokens_b
                meaningful_shared = {
                    t for t in shared if _is_identifier(t)
                }

                denom = max(len(all_tokens_a), len(all_tokens_b))
                token_score = (
                    len(meaningful_shared) / denom if denom > 0 else 0.0
                )

                pattern_score = 0.0
                if (line_a in line_patterns1
                        and line_b in line_patterns2):
                    if line_patterns1[line_a] == line_patterns2[line_b]:
                        pattern_score = 1.0

                combined = 0.6 * pattern_score + 0.4 * token_score

                if combined > best_score:
                    best_score = combined
                    best_shared = meaningful_shared
                    best_line_b = line_b

            if best_line_b is not None and best_score >= 0.2:
                # Assign patterns require >= 2 shared identifiers
                # unless score is very high (identical code)
                is_assign = (
                    best_line_b in line_patterns2
                    and line_patterns2.get(best_line_b) == "Assign"
                )
                min_shared = 2 if (is_assign and best_score <= 0.9) else 1
                if len(best_shared) >= min_shared:
                    evidence.append({
                        "type": "line_match",
                        "line_a": line_a,
                        "line_b": best_line_b,
                        "shared_tokens": sorted(best_shared),
                        "pattern_match": best_score > 0.5,
                    })
                    used_lines2.add(best_line_b)

        return similarity, evidence

    @staticmethod
    @functools.lru_cache(maxsize=4096)
    def _extract_line_pattern(line: str) -> Optional[str]:
        def _get_detailed_pattern(node) -> str:
            parts = [type(node).__name__]
            for child in ast.iter_child_nodes(node):
                parts.append(type(child).__name__)
            return "-".join(parts)

        stripped = line.strip()
        if not stripped:
            return None

        indent_level = (len(line) - len(line.lstrip())) // 4

        for prefix in ("for ", "if ", "while ", "def ", "class "):
            if stripped.startswith(prefix):
                try:
                    parseable = stripped + "\n    pass"
                    tree = ast.parse(parseable)
                    if tree.body:
                        node = tree.body[0]
                        if type(node).__name__ == "Assign":
                            return f"{indent_level}:Assign"
                        return f"{indent_level}:{_get_detailed_pattern(node)}"
                except SyntaxError:
                    pass

        try:
            tree = ast.parse(stripped)
        except SyntaxError:
            return None

        if not tree.body:
            return None

        node = tree.body[0]
        if type(node).__name__ == "Assign":
            return f"{indent_level}:Assign"
        return f"{indent_level}:{_get_detailed_pattern(node)}"

    @staticmethod
    def _map_tokens_to_lines(
        code: str, lines: List[str]
    ) -> Dict[str, List[int]]:
        mapping: Dict[str, List[int]] = {}
        tokenizer = CodeTokenizer()
        for line_no, line in enumerate(lines, start=1):
            try:
                tokens = tokenizer.tokenize(line)
            except Exception:
                tokens = line.split()
            for token in tokens:
                mapping.setdefault(token, []).append(line_no)
        return mapping

    def analyze(
        self, submission: Submission, context: Assignment
    ) -> AnalysisReport:
        tokens = self._tokenizer.tokenize(submission.code)
        ngrams = self._get_ngrams(tokens)
        return AnalysisReport(
            analyzer_id=self.analyzer_id,
            analyzer_version=self.analyzer_version,
            score=len(ngrams),
            rubric_feedback=(
                f"Token count: {len(tokens)}, "
                f"3-gram count: {len(ngrams)}"
            ),
        )


class AnalyzerRegistry:
    def __init__(self) -> None:
        self._factories: Dict[str, Callable[[], Analyzer]] = {}
        self._register_builtins()

    def _register_builtins(self) -> None:
        self.register("length", LengthAnalyzer)
        self.register("template", TemplateAnalyzer)
        self.register("jaccard", JaccardAnalyzer)

    def register(
        self, name: str, factory: Callable[[], Analyzer]
    ) -> None:
        self._factories[name] = factory

    def get_analyzer(self, name: str) -> Analyzer:
        if name not in self._factories:
            raise ValueError(f"Analyzer '{name}' is not registered.")
        return self._factories[name]()

    def list_analyzers(self) -> List[str]:
        return list(self._factories.keys())





def compute_pairwise_jaccard(
    submissions: List[Submission], top_k: int = 10
) -> List[Tuple[str, str, float]]:
    analyzer = JaccardAnalyzer()
    ngram_to_subs: Dict[str, List[int]] = defaultdict(list)
    sub_lens: List[int] = []

    for idx, sub in enumerate(submissions):
        tokens = analyzer._tokenizer.tokenize(sub.code)
        ngrams = analyzer._get_ngrams(tokens)
        sub_lens.append(len(ngrams))
        for ng in ngrams:
            ngram_to_subs[ng].append(idx)

    intersection_counts: Dict[Tuple[int, int], int] = defaultdict(int)
    max_df = max(50, int(len(submissions) * 0.15))

    for sub_indices in ngram_to_subs.values():
        if len(sub_indices) > max_df:
            continue
        for i in range(len(sub_indices)):
            idx1 = sub_indices[i]
            sid1 = submissions[idx1].student_id
            for j in range(i + 1, len(sub_indices)):
                idx2 = sub_indices[j]
                if sid1 == submissions[idx2].student_id:
                    continue
                intersection_counts[(idx1, idx2)] += 1

    pair_max_sim: Dict[Tuple[str, str], float] = {}

    for (idx1, idx2), inter_size in intersection_counts.items():
        union_size = sub_lens[idx1] + sub_lens[idx2] - inter_size
        if union_size == 0:
            continue

        sim = inter_size / union_size
        if sim > 0.0:
            sid1 = submissions[idx1].student_id
            sid2 = submissions[idx2].student_id
            pair_key = (sid1, sid2) if sid1 < sid2 else (sid2, sid1)
            if pair_key not in pair_max_sim or sim > pair_max_sim[pair_key]:
                pair_max_sim[pair_key] = sim

    pairs = [
        (sid1, sid2, round(sim, 4))
        for (sid1, sid2), sim in pair_max_sim.items()
    ]
    pairs.sort(key=lambda x: x[2], reverse=True)
    return pairs[:top_k]





def compute_pairwise_jaccard_with_evidence(
    submissions: List[Submission],
    top_k: int = 10,
    min_sim: float = 0.0,
) -> List[Tuple[str, str, float, List[Dict[str, object]]]]:
    analyzer = JaccardAnalyzer()
    ngram_to_subs: Dict[str, List[int]] = defaultdict(list)
    sub_ngrams: List[Set[str]] = []

    for idx, sub in enumerate(submissions):
        tokens = analyzer._tokenizer.tokenize(sub.code)
        ngrams = analyzer._get_ngrams(tokens)
        sub_ngrams.append(ngrams)
        for ng in ngrams:
            ngram_to_subs[ng].append(idx)

    intersection_counts: Dict[Tuple[int, int], int] = defaultdict(int)
    max_df = max(50, int(len(submissions) * 0.15))

    for sub_indices in ngram_to_subs.values():
        if len(sub_indices) > max_df:
            continue
        for i in range(len(sub_indices)):
            idx1 = sub_indices[i]
            sid1 = submissions[idx1].student_id
            for j in range(i + 1, len(sub_indices)):
                idx2 = sub_indices[j]
                if sid1 == submissions[idx2].student_id:
                    continue
                intersection_counts[(idx1, idx2)] += 1

    pair_max_sim: Dict[Tuple[str, str], Tuple[float, List[Dict[str, object]]]] = {}

    for (idx1, idx2), inter_size in intersection_counts.items():
        len1 = len(sub_ngrams[idx1])
        len2 = len(sub_ngrams[idx2])
        union_size = len1 + len2 - inter_size

        if union_size == 0:
            continue

        exact_sim = inter_size / union_size
        if exact_sim <= min_sim:
            continue

        sid1 = submissions[idx1].student_id
        sid2 = submissions[idx2].student_id
        pair_key = (sid1, sid2) if sid1 < sid2 else (sid2, sid1)

        if pair_key in pair_max_sim and exact_sim <= pair_max_sim[pair_key][0]:
            continue

        result = analyzer.analyze_pair_with_evidence(
            submissions[idx1], submissions[idx2]
        )
        if result is not None:
            sim, evidence = result
            if sim > min_sim:
                if pair_key not in pair_max_sim or sim > pair_max_sim[pair_key][0]:
                    pair_max_sim[pair_key] = (sim, evidence)

    pairs = [
        (sid1, sid2, round(sim, 4), ev)
        for (sid1, sid2), (sim, ev) in pair_max_sim.items()
    ]
    pairs.sort(key=lambda x: x[2], reverse=True)
    return pairs[:top_k]

