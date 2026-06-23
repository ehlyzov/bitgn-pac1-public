import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from exoskeleton.router import DEFAULT_ESCALATION_MODEL, DEFAULT_MINI_MODEL


EXPECTED_RUN_NAME = "[@aedificator]-[codex] For those who came after!"
EXPECTED_MODEL = DEFAULT_MINI_MODEL
EXPECTED_ESCALATION_MODEL = DEFAULT_ESCALATION_MODEL
EXPECTED_SANDBOX = "danger-full-access"
EXPECTED_TASK_COUNT = 43
DEFAULT_RUNS_DIR = "runs"
CODEX_READY_SENTINEL = "PAC1_CODEX_READY"


class GuardError(RuntimeError):
    pass


@dataclass(frozen=True)
class DevRunEvidence:
    run_id: str
    score: float
    trial_count: int
    incomplete: int


def parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values

    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        values[key] = value
    return values


def effective_env(project_dir: Path) -> dict[str, str]:
    values = parse_env_file(project_dir / ".env")
    values.update(os.environ)
    return values


def require_env(values: dict[str, str], key: str) -> str:
    value = values.get(key, "")
    if not value:
        raise GuardError(f"{key} is required but is empty")
    return value


def load_dev_evidence(project_dir: Path, run_id: str, runs_dir: str) -> DevRunEvidence:
    if not run_id:
        raise GuardError("DEV_RUN_ID is required for prod readiness checks")

    result_path = project_dir / runs_dir / run_id / "run-result.json"
    if not result_path.exists():
        raise GuardError(f"dev run result not found: {result_path}")

    result = json.loads(result_path.read_text())
    score = result.get("score")
    incomplete = result.get("incomplete")
    score_available = result.get("score_available")
    trials = result.get("trials", [])

    if score_available is not True:
        raise GuardError(f"{run_id}: score is not available")
    if score != 1.0:
        raise GuardError(f"{run_id}: expected score 1.0, got {score!r}")
    if incomplete != 0:
        raise GuardError(f"{run_id}: expected incomplete=0, got {incomplete!r}")
    if len(trials) != EXPECTED_TASK_COUNT:
        raise GuardError(f"{run_id}: expected {EXPECTED_TASK_COUNT} trials, got {len(trials)}")

    failed = [
        trial.get("task_id", f"#{index}")
        for index, trial in enumerate(trials, start=1)
        if trial.get("done") is not True or trial.get("score") != 1.0
    ]
    if failed:
        raise GuardError(f"{run_id}: non-passing trials: {', '.join(failed)}")

    return DevRunEvidence(
        run_id=run_id,
        score=float(score),
        trial_count=len(trials),
        incomplete=int(incomplete),
    )


def run_guard(
    project_dir: Path,
    dev_run_id: str,
    confirm_prod: bool,
    codex_smoke: bool = False,
    codex_timeout_sec: int = 120,
) -> list[str]:
    values = effective_env(project_dir)
    runs_dir = values.get("PAC1_RUNS_DIR") or DEFAULT_RUNS_DIR
    run_name = values.get("BITGN_RUN_NAME") or EXPECTED_RUN_NAME
    model = values.get("CODEX_MODEL") or EXPECTED_MODEL
    escalation_model = values.get("CODEX_ESCALATION_MODEL") or EXPECTED_ESCALATION_MODEL
    sandbox = values.get("CODEX_SANDBOX") or EXPECTED_SANDBOX

    require_env(values, "BITGN_API_KEY")
    if run_name != EXPECTED_RUN_NAME:
        raise GuardError(f"BITGN_RUN_NAME mismatch: expected {EXPECTED_RUN_NAME!r}, got {run_name!r}")
    if model != EXPECTED_MODEL:
        raise GuardError(f"CODEX_MODEL mismatch: expected {EXPECTED_MODEL!r}, got {model!r}")
    if escalation_model != EXPECTED_ESCALATION_MODEL:
        raise GuardError(
            "CODEX_ESCALATION_MODEL mismatch: "
            f"expected {EXPECTED_ESCALATION_MODEL!r}, got {escalation_model!r}"
        )
    if sandbox != EXPECTED_SANDBOX:
        raise GuardError(f"CODEX_SANDBOX mismatch: expected {EXPECTED_SANDBOX!r}, got {sandbox!r}")

    evidence = load_dev_evidence(project_dir, dev_run_id, runs_dir)

    lines = [
        "prod guard: OK",
        f"dev_run_id: {evidence.run_id}",
        f"dev_score: {evidence.score}",
        f"dev_trials: {evidence.trial_count}",
        f"run_name: {run_name}",
        f"codex_model: {model}",
        f"codex_escalation_model: {escalation_model}",
        f"codex_sandbox: {sandbox}",
    ]

    proxy_keys = [key for key in ("ALL_PROXY", "HTTPS_PROXY", "HTTP_PROXY") if values.get(key)]
    if proxy_keys:
        lines.append(f"proxy_warning: {', '.join(proxy_keys)} set; direct BitGN API access was used for verified dev runs")

    if confirm_prod:
        lines.append("prod_confirmation: CONFIRM_PROD=1 accepted")
    else:
        lines.append("prod_confirmation: not requested")

    if codex_smoke:
        smoke = run_codex_smoke(project_dir, model, sandbox, codex_timeout_sec)
        lines.append(f"codex_smoke: {smoke}")
        escalation_smoke = run_codex_smoke(
            project_dir,
            escalation_model,
            sandbox,
            codex_timeout_sec,
        )
        lines.append(f"codex_escalation_smoke: {escalation_smoke}")
    else:
        lines.append("codex_smoke: not requested")
        lines.append("codex_escalation_smoke: not requested")

    return lines


def run_codex_smoke(project_dir: Path, model: str, sandbox: str, timeout_sec: int) -> str:
    command = [
        "codex",
        "exec",
        "--ignore-user-config",
        "--skip-git-repo-check",
        "--sandbox",
        sandbox,
        "--color",
        "never",
        "--model",
        model,
        f"Return exactly: {CODEX_READY_SENTINEL}",
    ]
    try:
        completed = subprocess.run(
            command,
            cwd=project_dir,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except FileNotFoundError as exc:
        raise GuardError("codex CLI is not installed or not on PATH") from exc
    except subprocess.TimeoutExpired as exc:
        raise GuardError(f"codex smoke timed out after {timeout_sec}s") from exc

    combined = "\n".join(part for part in [completed.stdout, completed.stderr] if part)
    if completed.returncode != 0:
        excerpt = combined.strip().splitlines()[-1:] or ["no output"]
        raise GuardError(f"codex smoke failed with exit {completed.returncode}: {excerpt[0]}")
    if CODEX_READY_SENTINEL not in combined:
        raise GuardError("codex smoke did not return the readiness sentinel")
    return "OK"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Guard a PAC1 prod run with current dev evidence.")
    parser.add_argument(
        "--dev-run-id",
        default=os.getenv("DEV_RUN_ID", ""),
        help="Full green bitgn/pac1-dev run id to use as prod evidence.",
    )
    parser.add_argument(
        "--confirm-prod",
        action="store_true",
        help="Require CONFIRM_PROD=1 and mark this check as a prod-run gate.",
    )
    parser.add_argument(
        "--codex-smoke",
        action="store_true",
        help="Run a short Codex CLI model/auth smoke test before allowing prod.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.confirm_prod and os.getenv("CONFIRM_PROD") != "1":
        print("prod guard: FAIL: CONFIRM_PROD=1 is required", file=sys.stderr)
        return 2

    try:
        timeout_sec = int(os.getenv("CODEX_PREFLIGHT_TIMEOUT_SEC") or "120")
        for line in run_guard(
            Path.cwd(),
            args.dev_run_id,
            args.confirm_prod,
            codex_smoke=args.codex_smoke,
            codex_timeout_sec=timeout_sec,
        ):
            print(line)
    except GuardError as exc:
        print(f"prod guard: FAIL: {exc}", file=sys.stderr)
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
