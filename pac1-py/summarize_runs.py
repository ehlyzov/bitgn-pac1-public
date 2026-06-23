import argparse
import json
from pathlib import Path
from typing import Any


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize PAC1 Codex run artifacts.")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--run-id", default="latest")
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    run_dir = _select_run_dir(runs_dir, args.run_id)
    markdown = render_summary(run_dir)

    if args.output:
        Path(args.output).write_text(markdown, encoding="utf-8")
    else:
        print(markdown)
    return 0


def render_summary(run_dir: Path) -> str:
    manifest = _read_json(run_dir / "run-manifest.json")
    result = _read_json(run_dir / "run-result.json")
    progress = _read_json(run_dir / "run-progress.json")
    task_dirs = sorted(path for path in run_dir.iterdir() if path.is_dir())
    result_by_task = {row["task_id"]: row for row in result.get("trials", [])}
    progress_by_task = {row["task_id"]: row for row in progress.get("trials", [])}

    lines = [
        f"# PAC1 Artifact Summary: {run_dir.name}",
        "",
        f"- Run name: `{manifest.get('run_name', 'unknown')}`",
        f"- Benchmark: `{manifest.get('benchmark_id', 'unknown')}`",
        f"- Score: `{result.get('score', 'unknown')}`",
        f"- Incomplete: `{result.get('incomplete', 'unknown')}`",
        f"- Task filter: `{', '.join(manifest.get('task_filter') or []) or 'full run'}`",
        "",
        "## Task Table",
        "",
        "| Task | Status | Outcome | Score | Evidence | Stdout lines | Failure class |",
        "| --- | --- | --- | ---: | ---: | ---: | --- |",
    ]

    for task_dir in task_dirs:
        workspace = task_dir / "workspace"
        task_id = task_dir.name
        completion = _read_json(workspace / "codex-final.json")
        status = _read_json(workspace / "solver-status.json")
        result_row = result_by_task.get(task_id, {})
        progress_row = progress_by_task.get(task_id, {})
        evidence_rows = _read_jsonl(workspace / "evidence.jsonl")
        stdout_lines = _line_count(workspace / "codex.stdout.jsonl")
        failure_class = classify_failure(status, result_row, progress_row)
        lines.append(
            "| {task} | {status} | {outcome} | {score} | {evidence} | {stdout} | {failure} |".format(
                task=task_id,
                status=status.get("status") or progress_row.get("status") or "",
                outcome=completion.get("outcome") or progress_row.get("outcome") or "",
                score=result_row.get("score", ""),
                evidence=len(evidence_rows),
                stdout=stdout_lines,
                failure=failure_class,
            )
        )

    lines.extend(
        [
            "",
            "## Hardening Signals",
            "",
            "- `failed_timeout`: reduce tool-output noise, add workflow routing, or raise timeout deliberately.",
            "- `failed_validation`: add a second Codex repair pass using the validation error.",
            "- `failed_submit`: inspect BitGN runtime/API health before changing solver policy.",
            "- `score < 1`: compare `codex-final.json`, `evidence.jsonl`, and scorer detail; change one rule per rerun.",
        ]
    )
    return "\n".join(lines) + "\n"


def classify_failure(
    status: dict[str, Any],
    result_row: dict[str, Any],
    progress_row: dict[str, Any],
) -> str:
    status_name = status.get("status") or progress_row.get("status")
    if status_name in {"failed_timeout", "failed_validation", "failed_submit", "failed_codex"}:
        return status_name
    if progress_row.get("error"):
        return "solver_error"
    if result_row and result_row.get("done") and result_row.get("score") == 1.0:
        return "pass"
    if result_row and result_row.get("done"):
        details = " ".join(result_row.get("score_detail") or []).lower()
        if "ground" in details or "ref" in details:
            return "evidence_or_refs"
        if "outcome" in details:
            return "outcome_mismatch"
        if "file" in details or "diff" in details or "content" in details:
            return "state_or_content"
        return "score_miss"
    return "incomplete"


def _select_run_dir(runs_dir: Path, run_id: str) -> Path:
    if run_id != "latest":
        return runs_dir / run_id
    candidates = [path for path in runs_dir.iterdir() if path.is_dir()]
    if not candidates:
        raise SystemExit(f"no run directories under {runs_dir}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _line_count(path: Path) -> int:
    if not path.exists():
        return 0
    return len(path.read_text(encoding="utf-8").splitlines())


if __name__ == "__main__":
    raise SystemExit(main())
