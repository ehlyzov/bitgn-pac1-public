import json
import tempfile
import unittest
from pathlib import Path

from exoskeleton.evidence import EvidenceLedger


class ExoskeletonEvidenceTests(unittest.TestCase):
    def test_ledger_loads_normalizes_and_deduplicates_refs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            evidence_path = Path(tmp) / "evidence.jsonl"
            evidence_path.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "observed_refs": ["50_finance/invoices/a.md", "/50_finance/invoices/a.md"],
                                "mutated_refs": ["60_outbox/outbox/mail.md"],
                            }
                        ),
                        json.dumps(
                            {
                                "observed_refs": ["/99_system/workflows/sending-email.md"],
                                "mutated_refs": [],
                            }
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            ledger = EvidenceLedger.from_jsonl(evidence_path)

        self.assertEqual(
            ledger.observed_refs,
            frozenset(
                {
                    "/50_finance/invoices/a.md",
                    "/60_outbox/outbox/mail.md",
                    "/99_system/workflows/sending-email.md",
                }
            ),
        )
        self.assertEqual(ledger.mutated_refs, frozenset({"/60_outbox/outbox/mail.md"}))

    def test_assemble_refs_keeps_candidate_order_and_required_refs(self) -> None:
        ledger = EvidenceLedger(
            observed_refs=frozenset(
                {
                    "/50_finance/invoices/a.md",
                    "/60_outbox/outbox/mail.md",
                    "/99_system/workflows/sending-email.md",
                }
            ),
            mutated_refs=frozenset({"/60_outbox/outbox/mail.md"}),
        )

        refs = ledger.assemble_refs(
            [
                "50_finance/invoices/a.md",
                "/50_finance/invoices/a.md",
                "/60_outbox/outbox/mail.md",
            ],
            required_refs=["/99_system/workflows/sending-email.md"],
        )

        self.assertEqual(
            refs,
            [
                "/50_finance/invoices/a.md",
                "/60_outbox/outbox/mail.md",
                "/99_system/workflows/sending-email.md",
            ],
        )

    def test_assemble_refs_rejects_unobserved_refs(self) -> None:
        ledger = EvidenceLedger(observed_refs=frozenset({"/seen.md"}), mutated_refs=frozenset())

        with self.assertRaisesRegex(ValueError, "unobserved grounding_ref"):
            ledger.assemble_refs(["/missing.md"])


if __name__ == "__main__":
    unittest.main()
