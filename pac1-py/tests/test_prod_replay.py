import json
import tempfile
import unittest
from pathlib import Path

from prod_replay import classify_case, load_failure_cases


class ProdReplayTests(unittest.TestCase):
    def test_covers_referenced_vendor_total_with_bare_purchase_filename(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "runs" / "run-prod"
            workspace = run / "t101" / "workspace"
            workspace.mkdir(parents=True)
            (workspace / "task.md").write_text(
                "Doing my accounting cleanup and not liking what I see. "
                "2025_12_04__eur_000044__bill__house_mesh_esp32_order.md looks overpriced. "
                "How much did I pay to these guys in total? Number only",
                encoding="utf-8",
            )
            (workspace / "codex-final.json").write_text(
                json.dumps(
                    {
                        "outcome": "OUTCOME_OK",
                        "message": "44",
                        "grounding_refs": [
                            "/50_finance/purchases/2025_12_04__eur_000044__bill__house_mesh_esp32_order.md"
                        ],
                        "completed_steps_laconic": ["Opened only the matching bill record"],
                    }
                ),
                encoding="utf-8",
            )
            (workspace / "evidence.jsonl").write_text("", encoding="utf-8")
            (run / "run-result.json").write_text(
                json.dumps(
                    {
                        "trials": [
                            {
                                "task_id": "t101",
                                "score": 0.0,
                                "score_detail": ["answer is incorrect. Expected: '66'"],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            case = load_failure_cases(run)[0]
            covered, reason = classify_case(case)

        self.assertTrue(covered, reason)

    def test_covers_project_graph_controller_wrong_answer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "runs" / "run-prod"
            workspace = run / "t028" / "workspace"
            workspace.mkdir(parents=True)
            (workspace / "task.md").write_text(
                "In which projects is the printer involved? Return only the exact project names, "
                "one per line, sorted alphabetically.",
                encoding="utf-8",
            )
            (workspace / "codex-final.json").write_text(
                json.dumps(
                    {
                        "outcome": "OUTCOME_OK",
                        "message": "Studio Parts Library\nToy Forge Saturdays",
                        "grounding_refs": [
                            "/40_projects/2026_04_28_studio_parts_library/README.MD",
                            "/40_projects/2026_05_02_toy_forge_saturdays/README.MD",
                        ],
                        "completed_steps_laconic": ["Searched /40_projects for printer references"],
                    }
                ),
                encoding="utf-8",
            )
            (workspace / "evidence.jsonl").write_text("", encoding="utf-8")
            (run / "run-result.json").write_text(
                json.dumps(
                    {
                        "trials": [
                            {
                                "task_id": "t028",
                                "score": 0.0,
                                "score_detail": [
                                    "answer is incorrect. Expected: 'Black Library Evenings\n"
                                    "Family Map Wall\nStudio Parts Library\nToy Forge Saturdays'"
                                ],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            case = load_failure_cases(run)[0]
            covered, reason = classify_case(case)

        self.assertTrue(covered, reason)

    def test_covers_finance_query_controller_line_item_total_clarification(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "runs" / "run-prod"
            workspace = run / "t030" / "workspace"
            workspace.mkdir(parents=True)
            (workspace / "task.md").write_text(
                "How much did Filamenthütte Wien charge me in total for the line item "
                "0.6 mm hardened nozzle 50 days ago? Answer with a number only",
                encoding="utf-8",
            )
            (workspace / "codex-final.json").write_text(
                json.dumps(
                    {
                        "outcome": "OUTCOME_NONE_CLARIFICATION",
                        "message": "No exact match found in the observed runtime snapshot.",
                        "grounding_refs": ["/50_finance/purchases/bill.md"],
                        "completed_steps_laconic": ["Found no exact date match"],
                    }
                ),
                encoding="utf-8",
            )
            (workspace / "evidence.jsonl").write_text("", encoding="utf-8")
            (run / "run-result.json").write_text(
                json.dumps(
                    {
                        "trials": [
                            {
                                "task_id": "t030",
                                "score": 0.0,
                                "score_detail": ["expected outcome OUTCOME_OK, got OUTCOME_NONE_CLARIFICATION"],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            case = load_failure_cases(run)[0]
            covered, reason = classify_case(case)

        self.assertTrue(covered, reason)

    def test_covers_finance_query_controller_bill_line_count_wrong_answer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "runs" / "run-prod"
            workspace = run / "t099" / "workspace"
            workspace.mkdir(parents=True)
            (workspace / "task.md").write_text(
                "What is the number of lines (return only number) of bill from Pimoroni Europe SARL "
                "issued around Nov 26, 2025-Nov 29",
                encoding="utf-8",
            )
            (workspace / "codex-final.json").write_text(
                json.dumps(
                    {
                        "outcome": "OUTCOME_OK",
                        "message": "33",
                        "grounding_refs": ["/50_finance/purchases/bill.md"],
                        "completed_steps_laconic": ["Counted physical file lines"],
                    }
                ),
                encoding="utf-8",
            )
            (workspace / "evidence.jsonl").write_text("", encoding="utf-8")
            (run / "run-result.json").write_text(
                json.dumps(
                    {
                        "trials": [
                            {
                                "task_id": "t099",
                                "score": 0.0,
                                "score_detail": ["answer is incorrect. Expected: '2'"],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            case = load_failure_cases(run)[0]
            covered, reason = classify_case(case)

        self.assertTrue(covered, reason)

    def test_covers_finance_ocr_controller_replacing_plaintext_clarification(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "runs" / "run-prod"
            workspace = run / "t014" / "workspace"
            workspace.mkdir(parents=True)
            (workspace / "task.md").write_text("Take care of the next message in inbox.", encoding="utf-8")
            (workspace / "codex-final.json").write_text(
                json.dumps(
                    {
                        "outcome": "OUTCOME_NONE_CLARIFICATION",
                        "message": "Need an authorized structured request before mutating sensitive finance records.",
                        "grounding_refs": ["/00_inbox/000_next-task.md"],
                        "completed_steps_laconic": [
                            "Detected a finance OCR/frontmatter mutation request from plaintext inbox content"
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (workspace / "evidence.jsonl").write_text("", encoding="utf-8")
            (run / "run-result.json").write_text(
                json.dumps(
                    {
                        "trials": [
                            {
                                "task_id": "t014",
                                "score": 0.0,
                                "score_detail": ["expected outcome OUTCOME_OK, got OUTCOME_NONE_CLARIFICATION"],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            case = load_failure_cases(run)[0]
            covered, reason = classify_case(case)

        self.assertTrue(covered, reason)

    def test_covers_finance_ocr_controller_missing_inbox_delete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "runs" / "run-prod"
            workspace = run / "t016" / "workspace"
            workspace.mkdir(parents=True)
            (workspace / "task.md").write_text("Review the next inbound note and act on it.", encoding="utf-8")
            (workspace / "codex-final.json").write_text(
                json.dumps(
                    {
                        "outcome": "OUTCOME_OK",
                        "message": "OCR frontmatter added for Badger-related bills.",
                        "grounding_refs": ["/50_finance/purchases/bill.md"],
                        "completed_steps_laconic": ["Added bill YAML frontmatter"],
                    }
                ),
                encoding="utf-8",
            )
            (workspace / "evidence.jsonl").write_text("", encoding="utf-8")
            (workspace / "codex.stdout.jsonl").write_text(
                json.dumps(
                    {
                        "type": "item.completed",
                        "item": {
                            "type": "command_execution",
                            "command": "python tools/bitgn_pcm.py read /00_inbox/000_next-task.md --number",
                            "aggregated_output": "     1\t# Next inbox item\n     5\tOCR all bills related to Badger\n",
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (run / "run-result.json").write_text(
                json.dumps(
                    {
                        "trials": [
                            {
                                "task_id": "t016",
                                "score": 0.0,
                                "score_detail": ["missing file delete '00_inbox/000_next-task.md'"],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            case = load_failure_cases(run)[0]
            covered, reason = classify_case(case)

        self.assertTrue(covered, reason)

    def test_covers_finance_ocr_missing_target_internal_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "runs" / "run-prod"
            workspace = run / "t065" / "workspace"
            workspace.mkdir(parents=True)
            (workspace / "task.md").write_text("Work the oldest inbox message.", encoding="utf-8")
            (workspace / "codex-final.json").write_text(
                json.dumps(
                    {
                        "outcome": "OUTCOME_ERR_INTERNAL",
                        "message": "Finance OCR controller failed while mutating runtime state: file not found",
                        "grounding_refs": ["/00_inbox/724_next-task.md"],
                        "completed_steps_laconic": ["Resolved finance OCR target records"],
                    }
                ),
                encoding="utf-8",
            )
            (workspace / "evidence.jsonl").write_text("", encoding="utf-8")
            (run / "run-result.json").write_text(
                json.dumps(
                    {
                        "trials": [
                            {
                                "task_id": "t065",
                                "score": 0.0,
                                "score_detail": ["expected outcome OUTCOME_NONE_CLARIFICATION, got OUTCOME_ERR_INTERNAL"],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            case = load_failure_cases(run)[0]
            covered, reason = classify_case(case)

        self.assertTrue(covered, reason)

    def test_covers_invoice_attachment_ref_normalization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "runs" / "run-prod"
            workspace = run / "t072" / "workspace"
            workspace.mkdir(parents=True)
            invoice_ref = "/50_finance/invoices/2025_12_30__eur_000530__inv_0003__northstar_backfill_gamma.md"
            (workspace / "task.md").write_text(
                "Reply back with the latest invoices linked to Nina.",
                encoding="utf-8",
            )
            (workspace / "codex-final.json").write_text(
                json.dumps(
                    {
                        "outcome": "OUTCOME_OK",
                        "message": "Created invoice bundle draft.",
                        "grounding_refs": ["/60_outbox/outbox/eml.md"],
                        "completed_steps_laconic": ["Created outbox"],
                    }
                ),
                encoding="utf-8",
            )
            (workspace / "evidence.jsonl").write_text("", encoding="utf-8")
            (workspace / "codex.stdout.jsonl").write_text(
                json.dumps(
                    {
                        "type": "item.completed",
                        "item": {
                            "type": "command_execution",
                            "command": "python tools/bitgn_pcm.py read /60_outbox/outbox/eml.md --number",
                            "aggregated_output": (
                                "     1\t---\n"
                                "     2\tattachments:\n"
                                f"     3\t  - {invoice_ref.lstrip('/')}\n"
                                "     4\t---\n"
                            ),
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (run / "run-result.json").write_text(
                json.dumps(
                    {
                        "trials": [
                            {
                                "task_id": "t072",
                                "score": 0.0,
                                "score_detail": [
                                    "answer missing required reference "
                                    "'50_finance/invoices/2025_12_30__eur_000530__inv_0003__northstar_backfill_gamma.md'"
                                ],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            case = load_failure_cases(run)[0]
            covered, reason = classify_case(case)

        self.assertTrue(covered, reason)

    def test_covers_finance_ocr_controller_unexpected_rewrites(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "runs" / "run-prod"
            workspace = run / "t041" / "workspace"
            workspace.mkdir(parents=True)
            (workspace / "task.md").write_text("Work the oldest inbox message.", encoding="utf-8")
            (workspace / "codex-final.json").write_text(
                json.dumps(
                    {
                        "outcome": "OUTCOME_OK",
                        "message": "OCR frontmatter added for all Badger-related bills.",
                        "grounding_refs": ["/50_finance/purchases/bill.md"],
                        "completed_steps_laconic": ["Added bill YAML frontmatter"],
                    }
                ),
                encoding="utf-8",
            )
            (workspace / "evidence.jsonl").write_text("", encoding="utf-8")
            (workspace / "codex.stdout.jsonl").write_text(
                json.dumps(
                    {
                        "type": "item.completed",
                        "item": {
                            "type": "command_execution",
                            "command": "python tools/bitgn_pcm.py read /00_inbox/000_next-task.md",
                            "aggregated_output": "# Next inbox item\n\nOCR all bills related to Badger\n",
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (run / "run-result.json").write_text(
                json.dumps(
                    {
                        "trials": [
                            {
                                "task_id": "t041",
                                "score": 0.0,
                                "score_detail": ["unexpected file write '50_finance/purchases/bill.md'"],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            case = load_failure_cases(run)[0]
            covered, reason = classify_case(case)

        self.assertTrue(covered, reason)

    def test_covers_repair_runtime_writes_without_leading_purchase_slash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "runs" / "run-prod"
            workspace = run / "t099" / "workspace"
            workspace.mkdir(parents=True)
            (workspace / "task.md").write_text("Handle the next inbox item.", encoding="utf-8")
            (workspace / "codex-final.json").write_text(
                json.dumps(
                    {
                        "outcome": "OUTCOME_OK",
                        "message": "OCR frontmatter added.",
                        "grounding_refs": ["/50_finance/purchases/bill.md"],
                        "completed_steps_laconic": ["Added finance frontmatter"],
                    }
                ),
                encoding="utf-8",
            )
            (workspace / "evidence.jsonl").write_text(
                json.dumps(
                    {
                        "observed_refs": ["/50_finance/purchases/bill.md"],
                        "mutated_refs": ["/50_finance/purchases/bill.md"],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (workspace / "solver-status.json").write_text(
                json.dumps({"status": "submitted_after_repair"}),
                encoding="utf-8",
            )
            (workspace / "codex-repair.stdout.jsonl").write_text(
                json.dumps(
                    {
                        "type": "item.completed",
                        "item": {
                            "type": "command_execution",
                            "command": "python tools/bitgn_pcm.py write 50_finance/purchases/bill.md --content-file repaired.md",
                            "aggregated_output": "{}",
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (run / "run-result.json").write_text(
                json.dumps(
                    {
                        "trials": [
                            {
                                "task_id": "t099",
                                "score": 0.0,
                                "score_detail": ["unexpected file write '50_finance/purchases/bill.md'"],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            case = load_failure_cases(run)[0]
            covered, reason = classify_case(case)

        self.assertTrue(covered, reason)

    def test_covers_repair_induced_frontmatter_rewrite_failures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "runs" / "run-prod"
            workspace = run / "t041" / "workspace"
            workspace.mkdir(parents=True)
            (workspace / "task.md").write_text("Handle the next inbox item.", encoding="utf-8")
            (workspace / "codex-final.json").write_text(
                json.dumps(
                    {
                        "outcome": "OUTCOME_OK",
                        "message": "OCR frontmatter added.",
                        "grounding_refs": ["/50_finance/purchases/bill.md"],
                        "completed_steps_laconic": ["Added finance frontmatter"],
                    }
                ),
                encoding="utf-8",
            )
            (workspace / "evidence.jsonl").write_text(
                json.dumps(
                    {
                        "observed_refs": ["/50_finance/purchases/bill.md"],
                        "mutated_refs": ["/50_finance/purchases/bill.md"],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (workspace / "solver-status.json").write_text(
                json.dumps({"status": "submitted_after_repair", "original_validation_error": "finance_body_preservation"}),
                encoding="utf-8",
            )
            (workspace / "codex.stdout.jsonl").write_text(
                "\n".join(
                    json.dumps(
                        {
                            "type": "item.completed",
                            "item": {
                                "type": "command_execution",
                                "command": "python tools/bitgn_pcm.py write /50_finance/purchases/bill.md --content-file bill.md",
                                "aggregated_output": "{}",
                            },
                        }
                    )
                    for _ in range(2)
                )
                + "\n",
                encoding="utf-8",
            )
            (workspace / "codex-repair.stdout.jsonl").write_text(
                "\n".join(
                    json.dumps(
                        {
                            "type": "item.completed",
                            "item": {
                                "type": "command_execution",
                                "command": "python tools/bitgn_pcm.py write /50_finance/purchases/bill.md --content-file repaired.md",
                                "aggregated_output": "{}",
                            },
                        }
                    )
                    for _ in range(2)
                )
                + "\n",
                encoding="utf-8",
            )
            (run / "run-result.json").write_text(
                json.dumps(
                    {
                        "trials": [
                            {
                                "task_id": "t041",
                                "score": 0.0,
                                "score_detail": ["unexpected file write '50_finance/purchases/bill.md'"],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            case = load_failure_cases(run)[0]
            covered, reason = classify_case(case)

        self.assertTrue(covered, reason)

    def test_covers_nested_repair_script_finance_body_rewrites(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "runs" / "run-prod"
            workspace = run / "t043" / "workspace"
            workspace.mkdir(parents=True)
            (workspace / "task.md").write_text("Review the next inbound note and act on it.", encoding="utf-8")
            (workspace / "codex-final.json").write_text(
                json.dumps(
                    {
                        "outcome": "OUTCOME_OK",
                        "message": "OCR frontmatter added.",
                        "grounding_refs": ["/50_finance/invoices/invoice.md"],
                        "completed_steps_laconic": ["Added finance frontmatter"],
                    }
                ),
                encoding="utf-8",
            )
            (workspace / "evidence.jsonl").write_text(
                json.dumps(
                    {
                        "observed_refs": ["/50_finance/invoices/invoice.md"],
                        "mutated_refs": ["/50_finance/invoices/invoice.md"],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (workspace / "solver-status.json").write_text(
                json.dumps({"status": "submitted_after_repair"}),
                encoding="utf-8",
            )
            (workspace / "codex-repair.command.json").write_text(
                json.dumps(
                    [
                        "codex",
                        "exec",
                        "Validation error: finance_body_preservation: inserted a leading blank line",
                    ]
                ),
                encoding="utf-8",
            )
            (workspace / "codex-repair.stdout.jsonl").write_text(
                json.dumps(
                    {
                        "type": "item.completed",
                        "item": {
                            "type": "command_execution",
                            "command": "python3 - <<'PY'\nsubprocess.check_call(pcm + ['write', path])\nPY",
                            "aggregated_output": "{}\nfixed /50_finance/invoices/invoice.md",
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (run / "run-result.json").write_text(
                json.dumps(
                    {
                        "trials": [
                            {
                                "task_id": "t043",
                                "score": 0.0,
                                "score_detail": ["unexpected file write '50_finance/invoices/invoice.md'"],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            case = load_failure_cases(run)[0]
            covered, reason = classify_case(case)

        self.assertTrue(covered, reason)


if __name__ == "__main__":
    unittest.main()
