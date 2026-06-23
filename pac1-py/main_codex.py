import json
import os
import textwrap
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from codex_solver import (
    DEFAULT_CODEX_ESCALATION_MODEL,
    DEFAULT_CODEX_MODEL,
    DEFAULT_CODEX_SANDBOX,
    CodexSolverConfig,
    CodexTrialSolver,
)


def load_dotenv(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


BITGN_URL = os.getenv("BITGN_HOST") or "https://api.bitgn.com"
BITGN_API_KEY = os.getenv("BITGN_API_KEY") or ""
BENCH_ID = os.getenv("BENCH_ID") or os.getenv("BENCHMARK_ID") or "bitgn/pac1-dev"
RUN_NAME = os.getenv("BITGN_RUN_NAME") or "[@aedificator]-[codex] For those who came after!"
RUNS_DIR = Path(os.getenv("PAC1_RUNS_DIR") or "runs")
HARNESS_RETRIES = int(os.getenv("BITGN_HARNESS_RETRIES") or "6")
HARNESS_RETRY_DELAY_SEC = float(os.getenv("BITGN_HARNESS_RETRY_DELAY_SEC") or "2")

CLI_RED = "\x1B[31m"
CLI_GREEN = "\x1B[32m"
CLI_CLR = "\x1B[0m"
CLI_BLUE = "\x1B[34m"


def main() -> None:
    from bitgn.harness_connect import HarnessServiceClientSync
    from bitgn.harness_pb2 import (
        EndTrialRequest,
        EvalPolicy,
        GetBenchmarkRequest,
        StartRunRequest,
        StartTrialRequest,
        StatusRequest,
        SubmitRunRequest,
    )
    from connectrpc.errors import ConnectError

    load_dotenv()
    bitgn_url = os.getenv("BITGN_HOST") or BITGN_URL
    bitgn_api_key = os.getenv("BITGN_API_KEY") or BITGN_API_KEY
    bench_id = os.getenv("BENCH_ID") or os.getenv("BENCHMARK_ID") or BENCH_ID
    run_name = os.getenv("BITGN_RUN_NAME") or RUN_NAME
    runs_dir = Path(os.getenv("PAC1_RUNS_DIR") or str(RUNS_DIR))
    harness_retries = int(os.getenv("BITGN_HARNESS_RETRIES") or str(HARNESS_RETRIES))
    harness_retry_delay_sec = float(
        os.getenv("BITGN_HARNESS_RETRY_DELAY_SEC") or str(HARNESS_RETRY_DELAY_SEC)
    )

    def retry(operation):
        return call_with_transient_retries(
            operation,
            attempts=harness_retries,
            delay_sec=harness_retry_delay_sec,
        )

    task_filter = set(os.sys.argv[1:])
    trial_records: list[dict[str, Any]] = []
    solver = CodexTrialSolver(
        CodexSolverConfig(
            model=os.getenv("CODEX_MODEL") or DEFAULT_CODEX_MODEL,
            escalation_model=os.getenv("CODEX_ESCALATION_MODEL") or DEFAULT_CODEX_ESCALATION_MODEL,
            sandbox=os.getenv("CODEX_SANDBOX") or DEFAULT_CODEX_SANDBOX,
            timeout_sec=int(os.getenv("CODEX_TIMEOUT_SEC") or "900"),
            submit_retries=int(os.getenv("CODEX_SUBMIT_RETRIES") or "6"),
            submit_retry_delay_sec=float(os.getenv("CODEX_SUBMIT_RETRY_DELAY_SEC") or "2"),
        )
    )

    try:
        client = HarnessServiceClientSync(bitgn_url)

        log("Connecting to BitGN " + str(retry(lambda: client.status(StatusRequest()))))
        res = retry(lambda: client.get_benchmark(GetBenchmarkRequest(benchmark_id=bench_id)))
        log(
            f"{EvalPolicy.Name(res.policy)} benchmark: {res.benchmark_id} "
            f"with {len(res.tasks)} tasks.\n{CLI_GREEN}{res.description}{CLI_CLR}"
        )

        run = retry(
            lambda: client.start_run(
                StartRunRequest(
                    name=run_name,
                    benchmark_id=bench_id,
                    api_key=bitgn_api_key,
                )
            )
        )
        run_dir = runs_dir / _safe_name(run.run_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        run_manifest = {
            "run_id": run.run_id,
            "run_name": run_name,
            "benchmark_id": bench_id,
            "task_filter": sorted(task_filter),
            "task_count": len(res.tasks),
            "trial_count": len(run.trial_ids),
            "started_at": _now_iso(),
            "codex": {
                "model": solver.config.model,
                "escalation_model": solver.config.escalation_model,
                "sandbox": solver.config.sandbox,
                "timeout_sec": solver.config.timeout_sec,
                "submit_retries": solver.config.submit_retries,
                "submit_retry_delay_sec": solver.config.submit_retry_delay_sec,
            },
        }
        _write_json(run_dir / "run-manifest.json", run_manifest)
        _write_progress(run_dir, run_manifest, trial_records)

        try:
            for trial_id in run.trial_ids:
                t = retry(
                    lambda trial_id=trial_id: client.start_trial(StartTrialRequest(trial_id=trial_id))
                )
                record: dict[str, Any] = {
                    "trial_id": t.trial_id,
                    "task_id": t.task_id,
                    "started_at": _now_iso(),
                    "instruction": t.instruction,
                    "selected": not task_filter or t.task_id in task_filter,
                }
                trial_records.append(record)
                _write_progress(run_dir, run_manifest, trial_records)

                if task_filter and t.task_id not in task_filter:
                    record["status"] = "skipped_by_filter"
                    record["ended_at"] = _now_iso()
                    _write_progress(run_dir, run_manifest, trial_records)
                    continue

                log(f"{'=' * 30} Starting task: {t.task_id} {'=' * 30}")
                log(f"{CLI_BLUE}{t.instruction}{CLI_CLR}\n{'-' * 80}")

                try:
                    completion = solver.solve(
                        base_dir=runs_dir,
                        run_id=run.run_id,
                        task_id=t.task_id,
                        task_text=t.instruction,
                        harness_url=t.harness_url,
                    )
                    record["status"] = "submitted"
                    record["outcome"] = completion.outcome
                    record["message"] = completion.message
                    record["grounding_refs"] = completion.grounding_refs
                    record["completed_steps_laconic"] = completion.completed_steps_laconic
                    log(f"{CLI_GREEN}Codex outcome: {completion.outcome}{CLI_CLR}")
                    log(completion.message)
                except Exception as exc:
                    record["status"] = "solver_failed"
                    record["error"] = str(exc)
                    log(f"{CLI_RED}Codex solver failed: {exc}{CLI_CLR}")

                retry(
                    lambda trial_id=t.trial_id: client.end_trial(EndTrialRequest(trial_id=trial_id))
                )
                record["ended_at"] = _now_iso()
                _write_progress(run_dir, run_manifest, trial_records)

        finally:
            log(f"\n{CLI_GREEN}>>>> Submitting run... <<<<{CLI_CLR}")
            result = retry(lambda: client.submit_run(SubmitRunRequest(run_id=run.run_id, force=True)))
            result_summary = _result_summary(result)
            _write_json(run_dir / "run-result.json", result_summary)
            _write_summary_md(run_dir / "run-summary.md", run_manifest, trial_records, result_summary)

            _log_result_scores(result)

    except ConnectError as exc:
        log(f"{exc.code}: {exc.message}")
    except KeyboardInterrupt:
        log(f"{CLI_RED}Interrupted{CLI_CLR}")


def log(message: str) -> None:
    print(message, flush=True)


def _log_result_scores(result: Any, *, logger=log) -> None:
    from bitgn.harness_pb2 import TRIAL_STATE_DONE

    if result.score_available:
        logger(f"FINAL SCORE: {result.score:0.2f}")
        incomplete = 0
        for t in result.trials:
            if t.state != TRIAL_STATE_DONE:
                incomplete += 1
                continue

            style = CLI_GREEN if t.score == 1 else CLI_RED
            explain = "\n" + textwrap.indent("\n".join(t.score_detail), "  ") + "\n"
            logger(
                f"- {t.task_id}: {style}Score: {t.score:0.2f}{CLI_CLR}{explain}".strip(
                    "\n "
                )
            )

        if incomplete > 0:
            logger(f"{CLI_RED}incomplete trials: {incomplete}{CLI_CLR}")
    else:
        logger(
            f"\n{CLI_RED}Score is not available. Results are sealed and will be revealed later{CLI_CLR}\n"
        )


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def call_with_transient_retries(
    operation,
    *,
    attempts: int = HARNESS_RETRIES,
    delay_sec: float = HARNESS_RETRY_DELAY_SEC,
):
    max_attempts = max(1, attempts)
    for attempt in range(1, max_attempts + 1):
        try:
            return operation()
        except Exception as exc:
            if attempt >= max_attempts or not _is_transient_transport_error(exc):
                raise
            if delay_sec > 0:
                time.sleep(delay_sec)
    raise RuntimeError("unreachable retry state")


def _is_transient_transport_error(exc: Exception) -> bool:
    text = str(exc).lower()
    transient_markers = (
        "tls handshake",
        "eof",
        "timeout",
        "timed out",
        "temporarily unavailable",
        "unavailable",
        "connection reset",
        "connection refused",
        "client error (connect)",
    )
    return any(marker in text for marker in transient_markers)


def _safe_name(value: str) -> str:
    return "".join(char if char.isalnum() or char in "._=-" else "_" for char in value or "unknown")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _write_progress(
    run_dir: Path,
    run_manifest: dict[str, Any],
    trial_records: list[dict[str, Any]],
) -> None:
    _write_json(
        run_dir / "run-progress.json",
        {
            "run": run_manifest,
            "updated_at": _now_iso(),
            "trials": trial_records,
        },
    )


def _result_summary(result: Any) -> dict[str, Any]:
    from bitgn.harness_pb2 import TRIAL_STATE_DONE

    trials = []
    incomplete = 0
    for trial in result.trials:
        done = trial.state == TRIAL_STATE_DONE
        if not done:
            incomplete += 1
        trials.append(
            {
                "task_id": trial.task_id,
                "state": int(trial.state),
                "done": done,
                "score": float(trial.score),
                "score_detail": list(trial.score_detail),
            }
        )
    return {
        "score_available": bool(result.score_available),
        "score": float(result.score) if result.score_available else None,
        "incomplete": incomplete,
        "trials": trials,
    }


def _write_summary_md(
    path: Path,
    run_manifest: dict[str, Any],
    trial_records: list[dict[str, Any]],
    result_summary: dict[str, Any],
) -> None:
    lines = [
        f"# PAC1 Run Summary: {run_manifest['run_id']}",
        "",
        f"- Run name: `{run_manifest['run_name']}`",
        f"- Benchmark: `{run_manifest['benchmark_id']}`",
        f"- Started: `{run_manifest['started_at']}`",
        f"- Model: `{run_manifest['codex']['model']}`",
        f"- Escalation model: `{run_manifest['codex'].get('escalation_model')}`",
        f"- Sandbox: `{run_manifest['codex']['sandbox']}`",
        f"- Timeout seconds: `{run_manifest['codex']['timeout_sec']}`",
        f"- Task filter: `{', '.join(run_manifest['task_filter']) or 'full run'}`",
        f"- Score available: `{result_summary['score_available']}`",
        f"- Score: `{result_summary['score']}`",
        f"- Incomplete: `{result_summary['incomplete']}`",
        "",
        "## Selected Trials",
        "",
        "| Task | Status | Outcome | Score | Notes |",
        "| --- | --- | --- | ---: | --- |",
    ]
    scores = {row["task_id"]: row for row in result_summary["trials"]}
    for record in trial_records:
        if not record.get("selected"):
            continue
        task_id = record["task_id"]
        score_row = scores.get(task_id, {})
        notes = "; ".join(score_row.get("score_detail") or [])
        if record.get("error"):
            notes = f"{record['error']} {notes}".strip()
        lines.append(
            "| {task} | {status} | {outcome} | {score} | {notes} |".format(
                task=task_id,
                status=record.get("status", ""),
                outcome=record.get("outcome", ""),
                score=score_row.get("score", ""),
                notes=notes.replace("|", "\\|"),
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
