import unittest
from pathlib import Path

from exoskeleton.dot_validation import validate_dot_file


class DotValidationTests(unittest.TestCase):
    def test_all_architecture_pipeline_dot_files_are_graphviz_valid(self) -> None:
        docs_dir = Path(__file__).resolve().parents[2] / "docs" / "architecture" / "pipelines"
        dot_files = sorted(docs_dir.glob("*.dot"))

        self.assertGreaterEqual(len(dot_files), 3)
        for path in dot_files:
            with self.subTest(path=path.name):
                validate_dot_file(path)


if __name__ == "__main__":
    unittest.main()
