import ast
import functools
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class ASTError:
    code: str
    message: str


@dataclass
class ASTReport:
    has_syntax_error: bool = False
    error: Optional[ASTError] = None
    num_nodes: int = 0
    node_types: List[str] = field(default_factory=list)
    num_functions: int = 0
    num_classes: int = 0
    num_assignments: int = 0
    num_returns: int = 0
    num_loops: int = 0
    num_calls: int = 0
    tree: Optional[ast.AST] = None


def _count_nodes(tree: ast.AST) -> tuple:
    type_counts: Dict[str, int] = {}
    num_functions = num_classes = num_assignments = 0
    num_returns = num_loops = num_calls = 0

    for node in ast.walk(tree):
        node_type = type(node).__name__
        type_counts[node_type] = type_counts.get(node_type, 0) + 1

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            num_functions += 1
        elif isinstance(node, ast.ClassDef):
            num_classes += 1
        elif isinstance(node, ast.Assign):
            num_assignments += 1
        elif isinstance(node, ast.Return):
            num_returns += 1
        elif isinstance(node, (ast.For, ast.While)):
            num_loops += 1
        elif isinstance(node, ast.Call):
            num_calls += 1

    total = sum(type_counts.values())
    return (
        total, type_counts, num_functions, num_classes,
        num_assignments, num_returns, num_loops, num_calls,
    )


def parse_code(code: str) -> ASTReport:
    if not code or not code.strip():
        return ASTReport(
            has_syntax_error=False, num_nodes=0, node_types=[],
            num_functions=0, num_classes=0, num_assignments=0,
            num_returns=0, num_loops=0, num_calls=0,
        )

    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as e:
        line_no = e.lineno or "?"
        msg = str(e.msg) or "invalid syntax"
        return ASTReport(
            has_syntax_error=True,
            error=ASTError(code="SYNTAX_ERROR", message=f"Line {line_no}: {msg}"),
        )

    (
        num_nodes, type_counts, num_functions, num_classes,
        num_assignments, num_returns, num_loops, num_calls,
    ) = _count_nodes(tree)

    return ASTReport(
        has_syntax_error=False, tree=tree,
        num_nodes=num_nodes, node_types=sorted(type_counts.keys()),
        num_functions=num_functions, num_classes=num_classes,
        num_assignments=num_assignments, num_returns=num_returns,
        num_loops=num_loops, num_calls=num_calls,
    )


@functools.lru_cache(maxsize=1024)
def parse_code_cached(code: str) -> tuple:
    report = parse_code(code)
    return (
        report.num_nodes, report.num_functions, report.num_classes,
        report.num_assignments, report.num_returns,
        report.num_loops, report.num_calls, report.has_syntax_error,
    )


class ASTParser:
    def __init__(self) -> None:
        self._cache: Dict[str, ASTReport] = {}

    def parse(self, code: str) -> ASTReport:
        if code in self._cache:
            return self._cache[code]
        report = parse_code(code)
        self._cache[code] = report
        return report

    def get_structural_signature(self, code: str) -> List[str]:
        report = self.parse(code)
        if report.has_syntax_error:
            return ["SYNTAX_ERROR"]
        if report.tree is None:
            return []

        signature: List[str] = []
        structural_types = {
            "FunctionDef", "AsyncFunctionDef", "ClassDef",
            "Assign", "AugAssign", "Return", "For", "While",
            "If", "Call", "Expr", "BinOp", "Compare", "UnaryOp",
            "AnnAssign", "Assert", "Raise", "Try", "With",
            "AsyncWith", "Global", "Nonlocal", "Delete",
        }
        for node in ast.walk(report.tree):
            if type(node).__name__ in structural_types:
                signature.append(type(node).__name__)

        return signature

    def structural_similarity(
        self, code1: str, code2: str
    ) -> Optional[float]:
        sig1 = self.get_structural_signature(code1)
        sig2 = self.get_structural_signature(code2)

        if not sig1 and not sig2:
            return None

        set1, set2 = set(sig1), set(sig2)
        union = set1 | set2
        if not union:
            return None

        return len(set1 & set2) / len(union)

    def structural_similarity_normalized(
        self, code1: str, code2: str
    ) -> Optional[float]:
        from educode.ast_normalizer import normalize_code

        sig1 = self.get_structural_signature(normalize_code(code1))
        sig2 = self.get_structural_signature(normalize_code(code2))

        if not sig1 and not sig2:
            return None
        if not sig1 or not sig2:
            return 0.0

        return self._lcs_length(sig1, sig2) / max(len(sig1), len(sig2))

    @staticmethod
    def _lcs_length(seq1: List[str], seq2: List[str]) -> int:
        m, n = len(seq1), len(seq2)
        dp = [[0] * (n + 1) for _ in range(m + 1)]

        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if seq1[i - 1] == seq2[j - 1]:
                    dp[i][j] = dp[i - 1][j - 1] + 1
                else:
                    dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

        return dp[m][n]
