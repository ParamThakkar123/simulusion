r"""Reproductions: the paper's score next to Simulusion's, with an honest status.

Each paper result (:data:`PAPER_RESULTS`) is compared with the runs recorded
under ``results/``; :func:`compare` turns them into a status of *reproduced*,
*partial*, *below paper*, *not comparable* or *not run* by fixed rules, so no
row can claim more than its runs show. ``simulusion reproductions`` prints the
table.

Recording a finished DreamerV3, IRIS or DIAMOND run, from the shell::

    simulusion reproductions submit runs/dreamer_v3_walker \
        --algorithm dreamer-v3 --benchmark dmc-proprio --task walker-walk

or from Python::

    from simulusion.benchmarks.reproductions import result_from_run_dir, save_result

    save_result(result_from_run_dir(
        "runs/dreamer_v3_walker", algorithm="dreamer-v3",
        benchmark="dmc-proprio", task="walker-walk", date="2026-12-03",
    ))
"""

from .papers import ALGORITHMS, PAPER_RESULTS, Algorithm, PaperResult, paper_protocol
from .registry import (
    RESULTS_DIR,
    AlgorithmStatus,
    Comparison,
    RunResult,
    algorithm_statuses,
    compare,
    comparisons,
    load_results,
    result_from_run_dir,
    save_result,
)
from .report import render, render_json, render_markdown, render_text

__all__ = [
    "ALGORITHMS",
    "PAPER_RESULTS",
    "RESULTS_DIR",
    "Algorithm",
    "AlgorithmStatus",
    "Comparison",
    "PaperResult",
    "RunResult",
    "algorithm_statuses",
    "compare",
    "comparisons",
    "load_results",
    "paper_protocol",
    "render",
    "render_json",
    "render_markdown",
    "render_text",
    "result_from_run_dir",
    "save_result",
]
