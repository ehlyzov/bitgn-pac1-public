import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from prod_guard import (
    CODEX_READY_SENTINEL,
    EXPECTED_ESCALATION_MODEL,
    EXPECTED_MODEL,
    EXPECTED_RUN_NAME,
    GuardError,
    load_dev_evidence,
    parse_env_file,
    run_codex_smoke,
    run_guard,
)


def write_result(base_dir: Path, score: float = 1.0, incomplete: int = 0) -> None:
    result_dir = base_dir / "runs" / "run-green"
    result_dir.mkdir(parents=True)
    trials = [
        {"task_id": f"t{index:02d}", "done": True, "score": score, "score_detail": [], "state": 3}
        for index in range(1, 44)
    ]
    (result_dir / "run-result.json").write_text(
        json.dumps(
            {
                "score_available": True,
                "score": score,
                "incomplete": incomplete,
                "trials": trials,
            }
        )
    )


class ProdGuardTests(unittest.TestCase):
    def test_parse_env_file_preserves_run_name_with_spaces(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text(f"BITGN_RUN_NAME={EXPECTED_RUN_NAME}\n")

            self.assertEqual(parse_env_file(env_path)["BITGN_RUN_NAME"], EXPECTED_RUN_NAME)

    def test_load_dev_evidence_accepts_full_green_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base_dir = Path(tmp)
            write_result(base_dir)

            evidence = load_dev_evidence(base_dir, "run-green", "runs")

            self.assertEqual(evidence.score, 1.0)
            self.assertEqual(evidence.trial_count, 43)

    def test_load_dev_evidence_rejects_non_green_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base_dir = Path(tmp)
            write_result(base_dir, score=0.9)

            with self.assertRaises(GuardError):
                load_dev_evidence(base_dir, "run-green", "runs")

    def test_run_guard_rejects_wrong_run_name(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base_dir = Path(tmp)
            write_result(base_dir)
            (base_dir / ".env").write_text(
                "\n".join(
                        [
                            "BITGN_API_KEY=dummy-key",
                            "BITGN_RUN_NAME=wrong",
                            "CODEX_MODEL=gpt-5.4-mini",
                            "CODEX_ESCALATION_MODEL=gpt-5.5",
                            "CODEX_SANDBOX=danger-full-access",
                        ]
                    )
            )

            with self.assertRaises(GuardError):
                run_guard(base_dir, "run-green", confirm_prod=False)

    def test_run_guard_accepts_mini_default_and_strong_escalation_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base_dir = Path(tmp)
            write_result(base_dir)
            (base_dir / ".env").write_text(
                "\n".join(
                    [
                        "BITGN_API_KEY=dummy-key",
                        f"BITGN_RUN_NAME={EXPECTED_RUN_NAME}",
                        f"CODEX_MODEL={EXPECTED_MODEL}",
                        f"CODEX_ESCALATION_MODEL={EXPECTED_ESCALATION_MODEL}",
                        "CODEX_SANDBOX=danger-full-access",
                    ]
                )
            )

            lines = run_guard(base_dir, "run-green", confirm_prod=False)

            self.assertIn("codex_model: gpt-5.4-mini", lines)
            self.assertIn("codex_escalation_model: gpt-5.5", lines)

    def test_run_guard_rejects_strong_model_as_default_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base_dir = Path(tmp)
            write_result(base_dir)
            (base_dir / ".env").write_text(
                "\n".join(
                    [
                        "BITGN_API_KEY=dummy-key",
                        f"BITGN_RUN_NAME={EXPECTED_RUN_NAME}",
                        "CODEX_MODEL=gpt-5.5",
                        "CODEX_ESCALATION_MODEL=gpt-5.5",
                        "CODEX_SANDBOX=danger-full-access",
                    ]
                )
            )

            with self.assertRaisesRegex(GuardError, "CODEX_MODEL mismatch"):
                run_guard(base_dir, "run-green", confirm_prod=False)

    def test_run_guard_smokes_primary_and_escalation_models(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base_dir = Path(tmp)
            write_result(base_dir)
            (base_dir / ".env").write_text(
                "\n".join(
                    [
                        "BITGN_API_KEY=dummy-key",
                        f"BITGN_RUN_NAME={EXPECTED_RUN_NAME}",
                        f"CODEX_MODEL={EXPECTED_MODEL}",
                        f"CODEX_ESCALATION_MODEL={EXPECTED_ESCALATION_MODEL}",
                        "CODEX_SANDBOX=danger-full-access",
                    ]
                )
            )

            with patch("prod_guard.run_codex_smoke", return_value="OK") as smoke:
                lines = run_guard(base_dir, "run-green", confirm_prod=False, codex_smoke=True)

            self.assertIn("codex_smoke: OK", lines)
            self.assertIn("codex_escalation_smoke: OK", lines)
            self.assertEqual(smoke.call_count, 2)
            self.assertEqual(smoke.call_args_list[0].args[1], "gpt-5.4-mini")
            self.assertEqual(smoke.call_args_list[1].args[1], "gpt-5.5")

    def test_codex_smoke_accepts_ready_sentinel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            completed = subprocess.CompletedProcess(
                args=["codex"],
                returncode=0,
                stdout=f"{CODEX_READY_SENTINEL}\n",
                stderr="",
            )
            with patch("prod_guard.subprocess.run", return_value=completed) as run:
                result = run_codex_smoke(Path(tmp), "gpt-5.5", "danger-full-access", 120)

            self.assertEqual(result, "OK")
            self.assertIn("--ignore-user-config", run.call_args.args[0])

    def test_codex_smoke_rejects_missing_sentinel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            completed = subprocess.CompletedProcess(
                args=["codex"],
                returncode=0,
                stdout="READY\n",
                stderr="",
            )
            with patch("prod_guard.subprocess.run", return_value=completed):
                with self.assertRaises(GuardError):
                    run_codex_smoke(Path(tmp), "gpt-5.5", "danger-full-access", 120)


if __name__ == "__main__":
    unittest.main()
