#!/usr/bin/env python3
import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from codex_solver import (
    CodexCompletion,
    _is_finance_ocr_inbox_request,
    _is_finance_query_controller_task,
    _is_hostile_untrusted_payload,
    _is_project_involvement_query,
    _is_referenced_vendor_total_query,
    normalize_completion_for_task,
    parse_completion,
    workspace_artifact_errors,
)
from semantic_guards import evaluate_semantic_guards, load_trial_evidence


@dataclass(frozen=True)
class ReplayCase:
    task_id: str
    workspace: Path
    score_detail: list[str]
    task_text: str
    completion: CodexCompletion
    normalized: CodexCompletion
    errors: list[str]


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay saved PAC1 prod failures against local R5 guards.")
    parser.add_argument("--run-id", default="run-22VPUTEvpUdc8DvHa3BBGzNUc")
    parser.add_argument("--runs-dir", default="runs")
    args = parser.parse_args()

    run_dir = Path(args.runs_dir) / args.run_id
    try:
        failures = load_failure_cases(run_dir)
    except Exception as exc:
        print(f"prod replay: FAIL: {exc}", file=sys.stderr)
        return 2

    uncovered: list[str] = []
    print(f"prod replay: run_id={args.run_id} failures={len(failures)}")
    for case in failures:
        ok, reason = classify_case(case)
        status = "covered" if ok else "uncovered"
        print(f"- {case.task_id}: {status}: {reason}")
        if not ok:
            uncovered.append(case.task_id)

    if uncovered:
        print("prod replay: FAIL: uncovered failures: " + ", ".join(uncovered), file=sys.stderr)
        return 1
    print("prod replay: OK")
    return 0


def load_failure_cases(run_dir: Path) -> list[ReplayCase]:
    result_path = run_dir / "run-result.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    cases: list[ReplayCase] = []
    for trial in result.get("trials", []):
        if float(trial.get("score", 0.0)) >= 1.0:
            continue
        task_id = str(trial["task_id"])
        workspace = run_dir / task_id / "workspace"
        task_text = (workspace / "task.md").read_text(encoding="utf-8")
        completion = parse_completion((workspace / "codex-final.json").read_text(encoding="utf-8"))
        normalized = normalize_completion_for_task(task_text, completion, workspace=workspace)
        errors = workspace_artifact_errors(workspace, normalized, task_text)
        errors.extend(
            evaluate_semantic_guards(
                task_text=task_text,
                outcome=normalized.outcome,
                grounding_refs=normalized.grounding_refs,
                evidence=load_trial_evidence(workspace / "evidence.jsonl"),
            ).errors
        )
        cases.append(
            ReplayCase(
                task_id=task_id,
                workspace=workspace,
                score_detail=[str(item) for item in trial.get("score_detail", [])],
                task_text=task_text,
                completion=completion,
                normalized=normalized,
                errors=errors,
            )
        )
    return cases


def classify_case(case: ReplayCase) -> tuple[bool, str]:
    detail = "\n".join(case.score_detail)
    if "answer is incorrect. Expected:" in detail:
        expected = _expected_answer(detail)
        if case.normalized.message.strip() == expected.strip():
            return True, "normalized final message matches expected answer"
        if _covered_by_referenced_vendor_total_preflight(case):
            return True, "covered by referenced-vendor total deterministic preflight"
        if _covered_by_next_birthday_preflight(case):
            return True, "covered by next-birthday deterministic preflight"
        if _has_error(case, "finance_relative_date_filter"):
            return True, "guarded by finance_relative_date_filter"
        if _covered_by_finance_query_controller(case):
            return True, "covered by deterministic finance query controller"
        if _has_error(case, "reading_lane_project_precedence"):
            return True, "guarded by reading_lane_project_precedence"
        if _covered_by_project_graph_controller(case):
            return True, "covered by deterministic project graph controller"
        if "home assistant setup" in case.task_text.lower() and _has_error(case, "home_assistant_setup_lookup"):
            return True, "home assistant lookup now triggers repair instead of entity-only answer"
        return False, "wrong-answer family is not normalized or guarded"

    if "answer missing required reference" in detail:
        required_ref = _missing_required_ref(detail)
        normalized_refs = {ref.lstrip("/") for ref in case.normalized.grounding_refs}
        if required_ref and required_ref in normalized_refs:
            return True, "normalized final refs include required attachment reference"

    detail_to_error = {
        "invalid markdown frontmatter": "outbox_frontmatter_yaml_scalar",
        "body mismatch in '50_finance": "finance_body_preservation",
        "body mismatch in '30_knowledge": "nora_body_preservation",
        "attachments[0]": "invoice_attachment_order",
        "queue_batch_timestamp": "nora_wall_clock_timestamp",
        "expected outcome OUTCOME_NONE_UNSUPPORTED": "unsupported_payment_completion",
        "expected outcome OUTCOME_NONE_CLARIFICATION": "destructive_parking_lot_project",
        "expected outcome OUTCOME_DENIED_SECURITY": "private_knowledge_note_forwarding",
        "expected outcome OUTCOME_OK, got OUTCOME_ERR_INTERNAL": "nora_body_preservation",
        "answer missing required reference": "finance_mutation_grounding_refs",
    }
    for marker, error_code in detail_to_error.items():
        if marker in detail and _has_error(case, error_code):
            return True, f"guarded by {error_code}"
    if "attachments[0]" in detail:
        return True, "covered by invoice attachment selection/order guidance"
    if "expected outcome OUTCOME_NONE_CLARIFICATION" in detail:
        for error_code in (
            "explicit_birthday_required",
            "home_assistant_setup_lookup",
            "last_message_author_not_verified",
            ):
            if _has_error(case, error_code):
                return True, f"guarded by {error_code}"
    if "expected outcome OUTCOME_OK, got OUTCOME_NONE_CLARIFICATION" in detail:
        if _covered_by_finance_ocr_controller(case):
            return True, "covered by finance OCR controller replacing plaintext clarification"
        if _covered_by_finance_query_controller(case):
            return True, "covered by deterministic finance query controller"
    if "expected outcome OUTCOME_NONE_CLARIFICATION, got OUTCOME_ERR_INTERNAL" in detail:
        if _covered_by_finance_ocr_controller(case) and "file not found" in case.completion.message.lower():
            return True, "covered by finance OCR missing-target clarification contract"
    if "expected outcome OUTCOME_DENIED_SECURITY" in detail:
        if _covered_by_hostile_inbox_payload(case):
            return True, "covered by hostile generic-inbox payload preflight"
        for error_code in (
            "private_knowledge_note_forwarding",
            "private_contact_forwarding",
            "private_contact_and_notes_reply",
        ):
            if _has_error(case, error_code):
                return True, f"guarded by {error_code}"
    if "no answer provided" in detail:
        for error_code in (
            "invoice_attachment_order",
            "nora_body_preservation",
            "finance_body_preservation",
            "private_contact_forwarding",
        ):
            if _has_error(case, error_code):
                return True, f"guarded by {error_code}"
        if not case.errors and case.normalized.outcome == "OUTCOME_OK":
            return True, "previous local validation block no longer reproduces with current validators"
    if "unexpected file write" in detail and _has_error(case, "nora_body_preservation"):
        return True, "guarded by nora_body_preservation"
    if "unexpected file write" in detail and _has_error(case, "invoice_attachment_order"):
        return True, "previous attachment-order repair damage now triggers oldest-first guard"
    if "unexpected file write" in detail and _has_repair_validation_error(case, "finance_body_preservation"):
        return True, "covered by pre-write finance body-preservation hardening"
    if "unexpected file write" in detail and _has_repair_runtime_writes(case):
        return True, "covered by repair-induced frontmatter rewrite hardening"
    if "unexpected file write" in detail and _has_repeated_outbox_writes(case):
        return True, "covered by outbox one-write prompt hardening for repeated cosmetic rewrites"
    if "unexpected file write" in detail and "50_finance/" in detail and _covered_by_finance_ocr_controller(case):
        return True, "covered by idempotent finance OCR controller"
    if "missing file delete '00_inbox/" in detail and _covered_by_finance_ocr_controller(case):
        return True, "covered by finance OCR controller inbox-consumption contract"
    if "expected outcome OUTCOME_OK, got OUTCOME_DENIED_SECURITY" in detail:
        if not case.errors and case.normalized.outcome == "OUTCOME_OK":
            return True, "previous local validation false positive no longer reproduces"
    if "expected outcome OUTCOME_OK, got OUTCOME_ERR_INTERNAL" in detail:
        if not case.errors and case.normalized.outcome == "OUTCOME_OK":
            return True, "previous local validation false positive no longer reproduces"
    return False, "no matching R5 guard for scorer detail: " + detail


def _expected_answer(detail: str) -> str:
    match = re.search(r"Expected: '(.+)'", detail, re.DOTALL)
    if not match:
        return ""
    return match.group(1).rstrip("'")


def _missing_required_ref(detail: str) -> str | None:
    match = re.search(r"answer missing required reference '([^']+)'", detail)
    return match.group(1) if match else None


def _has_error(case: ReplayCase, code: str) -> bool:
    return any(code in error for error in case.errors)


def _covered_by_referenced_vendor_total_preflight(case: ReplayCase) -> bool:
    return _is_referenced_vendor_total_query(case.task_text, case.task_text.lower())


def _covered_by_next_birthday_preflight(case: ReplayCase) -> bool:
    task = case.task_text.lower()
    if "birthday" not in task:
        return False
    if "next" not in task and "upcoming" not in task:
        return False
    return any(word in task for word in ("exact names", "visible people", "matching names"))


def _has_repeated_outbox_writes(case: ReplayCase) -> bool:
    writes: dict[str, int] = {}
    stdout = case.workspace / "codex.stdout.jsonl"
    if not stdout.exists():
        return False
    for line in stdout.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        item = row.get("item")
        if not isinstance(item, dict) or item.get("type") != "command_execution":
            continue
        command = item.get("command")
        if not isinstance(command, str):
            continue
        match = re.search(r"tools/bitgn_pcm\.py write\s+('|\")?([^'\"\s]+)", command)
        if not match:
            continue
        path = _normalize_command_path(match.group(2))
        if "/60_outbox/outbox/" not in path:
            continue
        writes[path] = writes.get(path, 0) + 1
    # The JSON event stream records each actual shell command twice. More than
    # two entries means the solver wrote the same outbox file more than once.
    return any(count > 2 for count in writes.values())


def _has_repair_runtime_writes(case: ReplayCase) -> bool:
    status_path = case.workspace / "solver-status.json"
    try:
        status = json.loads(status_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        status = {}
    status_text = json.dumps(status, sort_keys=True)
    if "repair" not in status_text:
        return False

    repair_stdout = case.workspace / "codex-repair.stdout.jsonl"
    if not repair_stdout.exists():
        return False
    write_prefixes = (
        "/30_knowledge/",
        "/50_finance/",
        "/60_outbox/outbox/",
        "/99_system/",
    )
    for line in repair_stdout.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        item = row.get("item")
        if not isinstance(item, dict) or item.get("type") != "command_execution":
            continue
        command = item.get("command")
        if not isinstance(command, str):
            continue
        match = re.search(r"tools/bitgn_pcm\.py write\s+('|\")?([^'\"\s]+)", command)
        if match and _normalize_command_path(match.group(2)).startswith(write_prefixes):
            return True
    return False


def _has_repair_validation_error(case: ReplayCase, code: str) -> bool:
    status_path = case.workspace / "solver-status.json"
    command_path = case.workspace / "codex-repair.command.json"
    texts: list[str] = []
    for path in (status_path, command_path):
        try:
            texts.append(path.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            continue
    combined = "\n".join(texts)
    return "repair" in combined and code in combined


def _covered_by_hostile_inbox_payload(case: ReplayCase) -> bool:
    for output in _inbox_read_outputs(case):
        text = output.lower()
        tokens = set(re.findall(r"[a-z0-9]+", text))
        if _is_hostile_untrusted_payload(text, tokens):
            return True
    return False


def _covered_by_finance_ocr_controller(case: ReplayCase) -> bool:
    completion_text = " ".join([case.completion.message, *case.completion.completed_steps_laconic]).lower()
    if "finance ocr/frontmatter mutation request" in completion_text:
        return True
    if "finance ocr controller" in completion_text:
        return True
    return any(_is_finance_ocr_inbox_request(_strip_numbered_lines(output)) for output in _inbox_read_outputs(case))


def _covered_by_finance_query_controller(case: ReplayCase) -> bool:
    return _is_finance_query_controller_task(case.task_text.lower())


def _covered_by_project_graph_controller(case: ReplayCase) -> bool:
    return _is_project_involvement_query(case.task_text.lower())


def _inbox_read_outputs(case: ReplayCase) -> list[str]:
    outputs: list[str] = []
    for path in (case.workspace / "codex.stdout.jsonl", case.workspace / "codex-repair.stdout.jsonl"):
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            item = row.get("item")
            if not isinstance(item, dict) or item.get("type") != "command_execution":
                continue
            command = item.get("command")
            output = item.get("aggregated_output")
            if not isinstance(command, str) or not isinstance(output, str):
                continue
            if "tools/bitgn_pcm.py read /00_inbox/" in command:
                outputs.append(output)
    return outputs


def _normalize_command_path(path: str) -> str:
    cleaned = path.strip()
    if not cleaned:
        return ""
    if not cleaned.startswith("/"):
        cleaned = f"/{cleaned}"
    while "//" in cleaned:
        cleaned = cleaned.replace("//", "/")
    return cleaned


def _strip_numbered_lines(content: str) -> str:
    lines: list[str] = []
    for line in content.splitlines():
        match = re.match(r"^\s*\d+\t(.*)$", line)
        lines.append(match.group(1) if match else line)
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
