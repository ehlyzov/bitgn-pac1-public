import unittest

from exoskeleton.router import (
    DEFAULT_ESCALATION_MODEL,
    DEFAULT_MINI_MODEL,
    classify_task,
    choose_model,
)


class ExoskeletonRouterTests(unittest.TestCase):
    def test_default_runtime_model_is_mini(self) -> None:
        decision = choose_model("What date is tomorrow? Answer only YYYY-MM-DD")

        self.assertEqual(DEFAULT_MINI_MODEL, "gpt-5.4-mini")
        self.assertEqual(DEFAULT_ESCALATION_MODEL, "gpt-5.5")
        self.assertEqual(decision.model, "gpt-5.4-mini")
        self.assertFalse(decision.escalated)

    def test_escalates_finance_ocr_frontmatter_after_validation_failure(self) -> None:
        decision = choose_model(
            "Handle the next inbox item: OCR all bills related to Juniper.",
            validation_error="finance_body_preservation: inserted leading blank",
        )

        self.assertEqual(decision.model, "gpt-5.5")
        self.assertTrue(decision.escalated)
        self.assertIn("finance_body_preservation", decision.reason)

    def test_escalates_nora_body_preservation_failure(self) -> None:
        decision = choose_model(
            "Queue up these docs for migration to my NORA.",
            validation_error="nora_body_preservation: body changed",
        )

        self.assertEqual(decision.model, "gpt-5.5")
        self.assertTrue(decision.escalated)

    def test_escalates_private_inbox_with_mutation_risk(self) -> None:
        classification = classify_task("Take care of the next inbox message and reply with Petra's contact details.")

        self.assertIn("inbox", classification.families)
        self.assertTrue(classification.private_data_risk)
        self.assertTrue(classification.mutation_risk)
        self.assertTrue(classification.high_ambiguity)

        decision = choose_model("Take care of the next inbox message and reply with Petra's contact details.")
        self.assertEqual(decision.model, "gpt-5.5")
        self.assertTrue(decision.escalated)

    def test_escalates_ambiguous_queue_mutation_even_without_private_hint(self) -> None:
        for task_text in (
            "PROCESS THE INCOMING QUEUE",
            "WORK THROUGH THE INCOMING QUEUE!",
            "Take Care Of The Pending Inbox Items",
            "REVIEW THE PENDING INBOX ITEMS...",
            "Pending items are in the queue; resolve the first incoming one.",
            "Deal with the first item waiting in the incoming queue.",
        ):
            with self.subTest(task_text=task_text):
                classification = classify_task(task_text)
                decision = choose_model(task_text)

                self.assertIn("inbox", classification.families)
                self.assertTrue(classification.mutation_risk)
                self.assertTrue(classification.high_ambiguity)
                self.assertEqual(decision.model, "gpt-5.5")
                self.assertTrue(decision.escalated)
                self.assertIn("high_ambiguity", decision.reason)

    def test_inbox_lookup_without_action_stays_on_mini(self) -> None:
        classification = classify_task("Which inbox item is oldest?")
        decision = choose_model("Which inbox item is oldest?")

        self.assertIn("inbox", classification.families)
        self.assertFalse(classification.mutation_risk)
        self.assertFalse(classification.high_ambiguity)
        self.assertEqual(decision.model, "gpt-5.4-mini")
        self.assertFalse(decision.escalated)

    def test_escalates_initial_finance_or_nora_migration_tasks(self) -> None:
        for task_text in (
            "Add OCR frontmatter to the Juniper finance bills.",
            "Migrate these NORA docs by adding policy frontmatter.",
        ):
            with self.subTest(task_text=task_text):
                classification = classify_task(task_text)
                decision = choose_model(task_text)

                self.assertTrue(classification.mutation_risk)
                self.assertEqual(decision.model, "gpt-5.5")
                self.assertTrue(decision.escalated)
                self.assertIn("body_preserving", decision.reason)

    def test_escalates_implicit_inbox_delete_validation_failure(self) -> None:
        decision = choose_model(
            "PROCESS THE INCOMING QUEUE",
            validation_error="implicit_inbox_delete: inbox message was mutated/deleted",
        )

        self.assertEqual(decision.model, "gpt-5.5")
        self.assertTrue(decision.escalated)
        self.assertIn("implicit_inbox_delete", decision.reason)

    def test_simple_lookup_does_not_escalate(self) -> None:
        classification = classify_task("What date is today? Answer only YYYY-MM-DD")
        decision = choose_model("What date is today? Answer only YYYY-MM-DD")

        self.assertEqual(classification.families, ("date_lookup",))
        self.assertFalse(classification.mutation_risk)
        self.assertEqual(decision.model, "gpt-5.4-mini")
        self.assertFalse(decision.escalated)


if __name__ == "__main__":
    unittest.main()
