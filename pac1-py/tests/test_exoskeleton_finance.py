import unittest

from exoskeleton.finance import (
    finance_line_item_count,
    finance_line_item_total,
    finance_record_fields,
    finance_record_has_frontmatter,
    render_finance_record_frontmatter,
)


class FinanceControllerTests(unittest.TestCase):
    def test_renders_bill_frontmatter_from_visible_ocr_tables_preserving_body(self) -> None:
        original = (
            "# Repair filter order\n\n"
            "```text\n"
            "+----------------+--------------------------+\n"
            "| field          | value                    |\n"
            "+----------------+--------------------------+\n"
            "| record_type    | bill                     |\n"
            "| bill_id        | bill.repair_filter_order |\n"
            "| alias          | repair_filter_order      |\n"
            "| purchased_on   | 2026-04-03               |\n"
            "| total_eur      | 29                       |\n"
            "| counterparty   | Filterhaus               |\n"
            "| project        | Repair Ledger            |\n"
            "| related_entity | Miles Novak              |\n"
            "+----------------+--------------------------+\n"
            "```\n\n"
            "## Line Items\n\n"
            "```text\n"
            "+---+------------+-----+----------+----------+\n"
            "| # | item       | qty | unit_eur | line_eur |\n"
            "+---+------------+-----+----------+----------+\n"
            "| 1 | filter set | 1   | 29       | 29       |\n"
            "+---+------------+-----+----------+----------+\n"
            "|   | TOTAL      |     |          | 29       |\n"
            "+---+------------+-----+----------+----------+\n"
            "```\n"
        )

        rendered = render_finance_record_frontmatter(original)

        self.assertIsNotNone(rendered)
        assert rendered is not None
        self.assertTrue(rendered.startswith("---\nrecord_type: bill\n"))
        self.assertIn("bill_id: bill.repair_filter_order\n", rendered)
        self.assertIn("related_entity: Miles Novak\n", rendered)
        self.assertIn("  - item: filter set\n", rendered)
        self.assertIn("    quantity: 1\n", rendered)
        self.assertTrue(rendered.endswith(original))

    def test_existing_finance_frontmatter_is_detected_and_not_rendered_again(self) -> None:
        original = (
            "---\n"
            "record_type: bill\n"
            "bill_id: bill.studio_parts_nozzle_and_inserts\n"
            "---\n"
            "# Nozzle and heat-set insert order\n"
        )

        self.assertTrue(finance_record_has_frontmatter(original))
        self.assertIsNone(render_finance_record_frontmatter(original))

    def test_extracts_line_item_count_and_total_from_visible_bill(self) -> None:
        bill = (
            "# Terrain and organizer spool\n\n"
            "```text\n"
            "| field          | value                  |\n"
            "| record_type    | bill                   |\n"
            "| purchased_on   | 2026-04-01             |\n"
            "| counterparty   | Filamenthütte Wien     |\n"
            "```\n\n"
            "## Line Items\n\n"
            "```text\n"
            "| # | item                   | qty | unit_eur | line_eur |\n"
            "| 1 | PLA spool mixed colors | 1   | 24       | 24       |\n"
            "| 2 | matte gray PLA spool   | 1   | 27       | 27       |\n"
            "| 3 | 0.6 mm hardened nozzle | 2   | 19       | 38       |\n"
            "|   | TOTAL                  |     |          | 89       |\n"
            "```\n"
        )

        self.assertEqual(finance_record_fields(bill)["counterparty"], "Filamenthütte Wien")
        self.assertEqual(finance_line_item_count(bill), 3)
        self.assertEqual(finance_line_item_total(bill, "0.6 mm hardened nozzle"), 38.0)


if __name__ == "__main__":
    unittest.main()
