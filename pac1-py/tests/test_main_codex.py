import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from main_codex import _log_result_scores, call_with_transient_retries


class HarnessRetryTests(unittest.TestCase):
    def test_retries_transient_tls_handshake_eof(self) -> None:
        calls = 0

        def flaky_call() -> str:
            nonlocal calls
            calls += 1
            if calls < 3:
                raise RuntimeError("tls handshake eof")
            return "ok"

        result = call_with_transient_retries(flaky_call, attempts=3, delay_sec=0)

        self.assertEqual(result, "ok")
        self.assertEqual(calls, 3)

    def test_does_not_retry_non_transient_errors(self) -> None:
        calls = 0

        def bad_call() -> str:
            nonlocal calls
            calls += 1
            raise RuntimeError("permission denied")

        with self.assertRaisesRegex(RuntimeError, "permission denied"):
            call_with_transient_retries(bad_call, attempts=3, delay_sec=0)

        self.assertEqual(calls, 1)


class ResultLoggingTests(unittest.TestCase):
    def test_logs_score_available_result_without_missing_trial_state_constant(self) -> None:
        fake_bitgn = types.ModuleType("bitgn")
        fake_harness_pb2 = types.ModuleType("bitgn.harness_pb2")
        fake_harness_pb2.TRIAL_STATE_DONE = 7
        messages: list[str] = []
        result = SimpleNamespace(
            score_available=True,
            score=1.0,
            trials=[
                SimpleNamespace(
                    task_id="t01",
                    state=7,
                    score=1.0,
                    score_detail=["ok"],
                )
            ],
        )

        with patch.dict(
            sys.modules,
            {"bitgn": fake_bitgn, "bitgn.harness_pb2": fake_harness_pb2},
        ):
            _log_result_scores(result, logger=messages.append)

        self.assertTrue(any("FINAL SCORE: 1.00" in message for message in messages))
        self.assertTrue(any("t01" in message for message in messages))


if __name__ == "__main__":
    unittest.main()
