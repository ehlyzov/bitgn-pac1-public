import unittest

from exoskeleton.mutation import validate_body_preserving_frontmatter


class ExoskeletonMutationTests(unittest.TestCase):
    def test_frontmatter_insert_preserving_existing_body_passes(self) -> None:
        original = "# Design\n\nBody.\n"
        candidate = "---\nrecord_type: note\n---\n# Design\n\nBody.\n"

        validate_body_preserving_frontmatter("/30_knowledge/notes/design.md", original, candidate)

    def test_rejects_leading_blank_inserted_before_original_body(self) -> None:
        original = "# Design\n\nBody.\n"
        candidate = "---\nrecord_type: note\n---\n\n# Design\n\nBody.\n"

        with self.assertRaisesRegex(ValueError, "body differs"):
            validate_body_preserving_frontmatter("/30_knowledge/notes/design.md", original, candidate)

    def test_rejects_body_rewrite(self) -> None:
        original = "# Design\n\nBody.\n"
        candidate = "---\nrecord_type: note\n---\n# Design\n\nChanged body.\n"

        with self.assertRaisesRegex(ValueError, "body differs"):
            validate_body_preserving_frontmatter("/30_knowledge/notes/design.md", original, candidate)

    def test_allows_only_trailing_newline_difference(self) -> None:
        original = "# Design\n\nBody."
        candidate = "---\nrecord_type: note\n---\n# Design\n\nBody.\n"

        validate_body_preserving_frontmatter("/30_knowledge/notes/design.md", original, candidate)

    def test_ignores_non_frontmatter_candidate(self) -> None:
        original = "# Design\n\nBody.\n"
        candidate = "# Design\n\nBody changed.\n"

        validate_body_preserving_frontmatter("/30_knowledge/notes/design.md", original, candidate)


if __name__ == "__main__":
    unittest.main()
