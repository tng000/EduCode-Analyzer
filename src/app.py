import dataclasses
import io
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

from educode.analyzer import (
    AnalyzerRegistry,
    compute_pairwise_jaccard_with_evidence,
)
from educode.ast_normalizer import normalize_code
from educode.ast_parser import ASTParser
from educode.ingestion import IngestionService
from educode.models import Submission
from educode.utils import compute_metrics, filter_template_code, handle_self_matches

ALGORITHM_TOKEN = "Token Baseline"
ALGORITHM_AST = "AST Structural"


def _compute_structural_similarity(code_a: str, code_b: str) -> float:
    parser = ASTParser()
    return parser.structural_similarity(code_a, code_b) or 0.0


def _compute_structural_similarity_normalized(
    code_a: str, code_b: str
) -> float:
    parser = ASTParser()
    return parser.structural_similarity_normalized(code_a, code_b) or 0.0


def _highlight_code_with_evidence(
    code: str, evidence_lines: set[int], prefix: str = ">>>"
) -> str:
    lines = code.splitlines()
    result = []
    for line_no, line in enumerate(lines, start=1):
        if line_no in evidence_lines:
            result.append(f"{prefix} {line}")
        else:
            result.append(line)
    return "\n".join(result)


def _run_token_analysis(
    service: IngestionService, registry: AnalyzerRegistry
) -> List[Dict[str, object]]:
    available = registry.list_analyzers()
    rows = []
    for sub in service.accepted:
        for analyzer_name in available:
            analyzer = registry.get_analyzer(analyzer_name)
            report = analyzer.analyze(sub, service.assignment)
            rows.append({
                "Submission ID": sub.submission_id,
                "Student ID": sub.student_id,
                "Analyzer": analyzer_name,
                "Score": report.score,
                "Similarity": report.similarity,
                "Feedback": report.rubric_feedback,
            })
    return rows


def _run_ast_analysis(
    service: IngestionService,
) -> List[Dict[str, object]]:
    parser = ASTParser()
    rows = []
    for sub in service.accepted:
        report = parser.parse(sub.code)
        rows.append({
            "Submission ID": sub.submission_id,
            "Student ID": sub.student_id,
            "Analyzer": "ast_parser",
            "Score": report.num_nodes,
            "Similarity": None,
            "Feedback": (
                f"Functions: {report.num_functions}, "
                f"Classes: {report.num_classes}, "
                f"Assignments: {report.num_assignments}, "
                f"Returns: {report.num_returns}, "
                f"Loops: {report.num_loops}, "
                f"Calls: {report.num_calls}"
            ),
        })
        if report.has_syntax_error and report.error:
            rows.append({
                "Submission ID": sub.submission_id,
                "Student ID": sub.student_id,
                "Analyzer": "ast_parser_error",
                "Score": None,
                "Similarity": None,
                "Feedback": (
                    f"{report.error.code}: {report.error.message}"
                ),
            })

    for sub in service.accepted:
        normalized = normalize_code(sub.code)
        display = normalized[:200]
        if len(normalized) > 200:
            display += "..."
        rows.append({
            "Submission ID": sub.submission_id,
            "Student ID": sub.student_id,
            "Analyzer": "ast_normalizer",
            "Score": len(normalized),
            "Similarity": None,
            "Feedback": display,
        })

    return rows


def _run_ast_pairwise_analysis(
    submissions: List[Submission], top_k: int
) -> List[tuple]:
    parser = ASTParser()
    pair_max_sim: Dict[tuple[str, str], float] = {}

    for i in range(len(submissions)):
        for j in range(i + 1, len(submissions)):
            sid1 = submissions[i].student_id
            sid2 = submissions[j].student_id
            if sid1 == sid2:
                continue

            sim = parser.structural_similarity(
                submissions[i].code, submissions[j].code
            )
            if sim is not None and sim > 0.0:
                pair_key = tuple(sorted((sid1, sid2)))
                if pair_key not in pair_max_sim or sim > pair_max_sim[pair_key]:
                    pair_max_sim[pair_key] = sim

    pairs = [
        (sid1, sid2, round(sim, 4))
        for (sid1, sid2), sim in pair_max_sim.items()
    ]
    pairs.sort(key=lambda x: x[2], reverse=True)
    return pairs[:top_k]


def main() -> None:
    st.set_page_config(page_title="EduCode Analyzer", layout="wide")
    st.title("EduCode Analyzer")

    st.sidebar.header("Analysis Engine")
    algorithm = st.sidebar.radio(
        "Select algorithm",
        [ALGORITHM_TOKEN, ALGORITHM_AST],
        index=0,
    )

    uploaded_file = st.file_uploader("Upload submissions", type=["jsonl"])

    if uploaded_file is not None:
        with tempfile.NamedTemporaryFile(
            delete=False, suffix=".jsonl"
        ) as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name

        try:
            service = IngestionService()
            service.process_file(tmp_path)

            accepted_list = []
            for sub in service.accepted:
                sub_dict = dataclasses.asdict(sub)
                sub_dict["timestamp"] = sub.timestamp.isoformat()
                accepted_list.append(sub_dict)

            output = {
                "accepted": accepted_list,
                "duplicate": service.duplicates,
                "errors": service.errors,
            }

            st.subheader("Processing Results")
            col1, col2, col3 = st.columns(3)
            col1.metric("Accepted", len(output["accepted"]))
            col2.metric("Duplicates", len(output["duplicate"]))
            col3.metric("Errors", len(output["errors"]))

            st.info(f"Active engine: **{algorithm}**")

            if service.accepted:
                st.subheader("Analysis Results")

                if algorithm == ALGORITHM_TOKEN:
                    registry = AnalyzerRegistry()
                    available = registry.list_analyzers()
                    st.subheader(f"Analyzers ({len(available)})")
                    st.markdown(f"Available: {', '.join(available)}")
                    rows = _run_token_analysis(service, registry)
                else:
                    rows = _run_ast_analysis(service)

                if rows:
                    df = pd.DataFrame(rows)
                    st.dataframe(df, width="stretch")

            if len(service.accepted) >= 2:
                st.subheader("Plagiarism Detection Results")
                top_k = st.slider("Top-K suspicious pairs", 2, 20, 10)

                # Task #18: Sensitivity slider for review_required threshold
                st.sidebar.header("Sensitivity")
                threshold = st.sidebar.slider(
                    "Review threshold",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.5,
                    step=0.05,
                    help="Minimum similarity score to flag as suspicious. "
                         "Pairs below this threshold will be filtered out.",
                )

                student_code: Dict[str, str] = {}
                student_submissions: Dict[str, List[str]] = {}
                cleaned_submissions: List[Submission] = []
                for sub in service.accepted:
                    # Task #20: Filter template code
                    clean_code = filter_template_code(
                        sub.code, service.assignment.permitted_templates
                    )
                    student_code[sub.student_id] = clean_code
                    student_submissions.setdefault(
                        sub.student_id, []
                    ).append(sub.submission_id)
                    cleaned_sub = dataclasses.replace(sub, code=clean_code)
                    cleaned_submissions.append(cleaned_sub)

                result = compute_pairwise_jaccard_with_evidence(
                    cleaned_submissions, top_k=top_k
                )
                suspicious_pairs = [
                    (p[0], p[1], p[2]) for p in result
                ]
                evidence_map: Dict[
                    tuple, List[Dict[str, object]]
                ] = {
                    (p[0], p[1]): p[3] for p in result
                }

                # Task #20: Handle self-matches
                suspicious_pairs = handle_self_matches(
                    suspicious_pairs, student_submissions
                )

                normalized_sims: Dict[tuple, float] = {}
                for a, b, _ in suspicious_pairs:
                    code_a = student_code.get(a, "")
                    code_b = student_code.get(b, "")
                    normalized_sims[(a, b)] = (
                        _compute_structural_similarity_normalized(
                            code_a, code_b
                        )
                    )

                suspicious_pairs = [
                    (a, b, s) for a, b, s in suspicious_pairs
                ]
                suspicious_pairs.sort(
                    key=lambda x: normalized_sims.get(
                        (x[0], x[1]), 0.0
                    ),
                    reverse=True,
                )

                # Task #18: Filter by threshold
                filtered_pairs = [
                    (a, b, s) for a, b, s in suspicious_pairs if s >= threshold
                ]

                # Task #18: Calculate metrics
                total_pairs = len(suspicious_pairs)
                metrics = compute_metrics(filtered_pairs, threshold, total_pairs)

                # Task #19: CSV Export
                csv_buffer = io.StringIO()
                if filtered_pairs:
                    export_df = pd.DataFrame([
                        {
                            "Student A": a,
                            "Student B": b,
                            "Token Similarity": round(s, 4),
                            "AST Similarity (norm)": round(
                                normalized_sims.get((a, b), 0.0), 4
                            ),
                        }
                        for a, b, s in filtered_pairs
                    ])
                    export_df.to_csv(csv_buffer, index=False)
                csv_buffer.seek(0)

                st.download_button(
                    label="Download filtered results as CSV",
                    data=csv_buffer.getvalue(),
                    file_name="plagiarism_report.csv",
                    mime="text/csv",
                    disabled=len(filtered_pairs) == 0,
                )

                # Task #18: Display metrics
                st.subheader("Evaluation Metrics")
                mc1, mc2, mc3, mc4 = st.columns(4)
                mc1.metric("Total Pairs", total_pairs)
                mc2.metric("Flagged (>= threshold)", metrics["flagged_pairs"])
                mc3.metric("Unflagged (< threshold)", metrics["unflagged_pairs"])
                mc4.metric("Mean Similarity", f"{metrics['mean_similarity']:.4f}")

                # Score distribution
                dist = metrics["score_distribution"]
                st.caption(
                    f"Score distribution: "
                    f"0.0-0.2: {dist['0.0-0.2']} | "
                    f"0.2-0.4: {dist['0.2-0.4']} | "
                    f"0.4-0.6: {dist['0.4-0.6']} | "
                    f"0.6-0.8: {dist['0.6-0.8']} | "
                    f"0.8-1.0: {dist['0.8-1.0']}"
                )
                st.caption(
                    f"Median: {metrics['median_similarity']:.4f} | "
                    f"Min: {metrics['min_similarity']:.4f} | "
                    f"Max: {metrics['max_similarity']:.4f}"
                )

                if filtered_pairs:
                    df = pd.DataFrame([
                        {
                            "Student A": a,
                            "Student B": b,
                            "Token Sim": round(s * 100),
                            "AST (norm)": round(
                                normalized_sims.get((a, b), 0.0) * 100
                            ),
                        }
                        for a, b, s in filtered_pairs
                    ])
                    st.dataframe(
                        df,
                        width="stretch",
                        column_config={
                            "Student A": st.column_config.TextColumn(
                                "Student A"
                            ),
                            "Student B": st.column_config.TextColumn(
                                "Student B"
                            ),
                            "Token Sim": st.column_config.ProgressColumn(
                                "Token Sim", min_value=0, max_value=100
                            ),
                            "AST (norm)": st.column_config.ProgressColumn(
                                "AST (norm)", min_value=0, max_value=100
                            ),
                        },
                    )

                    high_sim = [
                        p for p in filtered_pairs if p[2] >= 0.8
                    ]
                    if high_sim:
                        st.warning(
                            f"Found {len(high_sim)} pair(s) "
                            "with token similarity >= 80%"
                        )
                        for student_a, student_b, score in high_sim:
                            subs_a = ", ".join(
                                student_submissions.get(student_a, [])
                            )
                            subs_b = ", ".join(
                                student_submissions.get(student_b, [])
                            )
                            st.info(
                                f"**{student_a}** (submissions: {subs_a}) "
                                f"↔ "
                                f"**{student_b}** (submissions: {subs_b}): "
                                f"{score:.1%}"
                            )

                    critical_flags = []
                    warning_flags = []
                    for student_a, student_b, token_sim in (
                        filtered_pairs
                    ):
                        norm_sim = normalized_sims.get(
                            (student_a, student_b), 0.0
                        )
                        if norm_sim >= 0.8 and token_sim < 0.4:
                            critical_flags.append(
                                (student_a, student_b, norm_sim, token_sim)
                            )
                        elif norm_sim >= 0.6 and token_sim < 0.5:
                            warning_flags.append(
                                (student_a, student_b, norm_sim, token_sim)
                            )

                    if critical_flags:
                        st.error(
                            f"🚨 Found {len(critical_flags)} pair(s) with "
                            "**high normalized structural similarity but "
                            "low token match** — possible variable renaming:"
                        )
                        for student_a, student_b, norm_sim, token_sim in (
                            critical_flags
                        ):
                            subs_a = ", ".join(
                                student_submissions.get(student_a, [])
                            )
                            subs_b = ", ".join(
                                student_submissions.get(student_b, [])
                            )
                            st.error(
                                f"**{student_a}** (submissions: {subs_a}) "
                                f"↔ "
                                f"**{student_b}** (submissions: {subs_b}): "
                                f"Token: {token_sim:.1%} | "
                                f"AST (norm): {norm_sim:.1%}"
                            )

                    if warning_flags:
                        st.warning(
                            f"⚠️ Found {len(warning_flags)} pair(s) with "
                            "**moderate normalized structural similarity "
                            "but low token match** — possible partial copying:"
                        )
                        for student_a, student_b, norm_sim, token_sim in (
                            warning_flags
                        ):
                            subs_a = ", ".join(
                                student_submissions.get(student_a, [])
                            )
                            subs_b = ", ".join(
                                student_submissions.get(student_b, [])
                            )
                            st.warning(
                                f"**{student_a}** (submissions: {subs_a}) "
                                f"↔ "
                                f"**{student_b}** (submissions: {subs_b}): "
                                f"Token: {token_sim:.1%} | "
                                f"AST (norm): {norm_sim:.1%}"
                            )

                    pair_labels = [
                        f"#{i+1} {a} vs {b} "
                        f"(AST norm: {normalized_sims.get((a, b), 0.0):.0%})"
                        for i, (a, b, s) in enumerate(filtered_pairs)
                    ]
                    selected_label = st.radio(
                        "Select a pair to view diff",
                        ["(none)"] + pair_labels,
                        index=0,
                        key="pair_selector",
                    )

                    if selected_label != "(none)":
                        sel_idx = pair_labels.index(selected_label)
                        student_a, student_b, token_sim = (
                            filtered_pairs[sel_idx]
                        )
                        code_a = student_code.get(student_a, "")
                        code_b = student_code.get(student_b, "")
                        norm_sim = normalized_sims.get(
                            (student_a, student_b), 0.0
                        )

                        st.divider()
                        st.subheader(
                            f"Diff: {student_a} vs {student_b}"
                        )

                        col_tok, col_ast, col_info = st.columns(3)
                        with col_tok:
                            st.metric("Token Sim", f"{token_sim:.1%}")
                        with col_ast:
                            st.metric("AST (norm)", f"{norm_sim:.1%}")
                        with col_info:
                            if token_sim >= 0.8:
                                st.error(
                                    "🚨 Direct copy-paste "
                                    "(High token similarity)"
                                )
                            elif (norm_sim >= 0.8
                                  and token_sim < 0.65):
                                st.error("🚨 Possible variable renaming")
                            elif norm_sim >= 0.6:
                                st.warning(
                                    "⚠️ Possible partial copying "
                                    "/ refactoring"
                                )
                            else:
                                st.info("✅ Low similarity")

                        evidence_lines_a: set[int] = set()
                        evidence_lines_b: set[int] = set()
                        pair_key = (student_a, student_b)
                        if pair_key in evidence_map:
                            for ev in evidence_map[pair_key]:
                                if "line_a" in ev:
                                    evidence_lines_a.add(
                                        int(ev["line_a"])
                                    )
                                if "line_b" in ev:
                                    evidence_lines_b.add(
                                        int(ev["line_b"])
                                    )
                        else:
                            pair_key_rev = (student_b, student_a)
                            if pair_key_rev in evidence_map:
                                for ev in evidence_map[pair_key_rev]:
                                    if "line_a" in ev:
                                        evidence_lines_b.add(
                                            int(ev["line_a"])
                                        )
                                    if "line_b" in ev:
                                        evidence_lines_a.add(
                                            int(ev["line_b"])
                                        )

                        st.sidebar.subheader("Debug Info")
                        st.sidebar.markdown(
                            f"**Pair:** {student_a} ↔ {student_b}"
                        )
                        st.sidebar.markdown(
                            f"**Token Sim:** {token_sim:.1%}"
                        )
                        st.sidebar.markdown(
                            f"**AST (norm):** {norm_sim:.1%}"
                        )
                        st.sidebar.markdown(
                            f"**Evidence lines A:** "
                            f"{sorted(evidence_lines_a)}"
                        )
                        st.sidebar.markdown(
                            f"**Evidence lines B:** "
                            f"{sorted(evidence_lines_b)}"
                        )
                        st.sidebar.markdown(
                            f"**Total lines A:** "
                            f"{len(code_a.splitlines())}"
                        )
                        st.sidebar.markdown(
                            f"**Total lines B:** "
                            f"{len(code_b.splitlines())}"
                        )
                        if pair_key in evidence_map:
                            st.sidebar.markdown(
                                f"**Evidence count:** "
                                f"{len(evidence_map[pair_key])}"
                            )
                            st.sidebar.markdown("**Evidence details:**")
                            for ev in evidence_map[pair_key]:
                                st.sidebar.code(str(ev), language="")
                        else:
                            st.sidebar.error(
                                "No evidence found for this pair!"
                            )

                        col_a, col_b = st.columns(2)
                        with col_a:
                            st.markdown(f"**{student_a}**")
                            highlighted_a = _highlight_code_with_evidence(
                                code_a, evidence_lines_a
                            )
                            st.code(highlighted_a, language="python")

                        with col_b:
                            st.markdown(f"**{student_b}**")
                            highlighted_b = _highlight_code_with_evidence(
                                code_b, evidence_lines_b
                            )
                            st.code(highlighted_b, language="python")

                        st.caption(
                            f"Matched lines: {len(evidence_lines_a)} in "
                            f"{student_a}, "
                            f"{len(evidence_lines_b)} in {student_b}"
                        )
                else:
                    st.info("No suspicious pairs detected.")

            st.json(output)

        finally:
            Path(tmp_path).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
