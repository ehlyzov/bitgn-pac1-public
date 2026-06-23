import unittest

from exoskeleton.project_graph import (
    entity_ids_matching_query,
    project_linked_entities,
    project_name,
)


class ProjectGraphTests(unittest.TestCase):
    def test_entity_aliases_match_non_literal_query(self) -> None:
        entity = (
            "# Badger\n\n"
            "- id: `entity.badger`\n"
            "- kind: `printer`\n"
            "- aliases:\n"
            "  - `3d printer`\n"
            "  - `printer`\n"
        )

        self.assertEqual(entity_ids_matching_query("/10_entities/cast/badger.md", entity, "printer"), {"entity.badger"})

    def test_project_name_and_linked_entities_are_parsed_from_readme(self) -> None:
        readme = (
            "# Family Map Wall\n\n"
            "- alias: `family_map_wall`\n"
            "- linked_entities:\n"
            "  - `entity.petra`\n"
            "  - `entity.badger`\n\n"
            "The wall map uses printed brackets.\n"
        )

        self.assertEqual(project_name(readme), "Family Map Wall")
        self.assertEqual(project_linked_entities(readme), {"entity.petra", "entity.badger"})


if __name__ == "__main__":
    unittest.main()
