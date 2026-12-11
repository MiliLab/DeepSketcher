import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from deepsketcher.batch import run_batch


class BatchTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.manifest = self.root / "samples.jsonl"
        self.predictions = self.root / "predictions.jsonl"
        self.settings = {"model": "fixture", "max_edits": 2}
        self.manifest.write_text(
            '{"id": "1", "question": "first", "image": "fixture.png"}\n'
            '{"id": 2, "question": "second"}\n',
            encoding="utf-8",
        )

    def run_predictions(self, generate, resume=False):
        return run_batch(self.manifest, self.predictions, self.settings, generate, resume=resume)

    def test_resume_after_interruption(self):
        generate = Mock(side_effect=["<ANSWER>a</ANSWER>", RuntimeError("interrupted")])
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.run_predictions(generate)
        self.assertEqual(generate.call_args_list[0].args[0][0]["value"], self.root / "fixture.png")
        generate = Mock(return_value=r"Response: \boxed{b}")
        self.assertEqual(self.run_predictions(generate, resume=True), (1, 2))
        self.assertEqual(generate.call_args.args[0], [{"type": "text", "value": "second"}])
        rows = [json.loads(line) for line in self.predictions.read_text().splitlines()]
        self.assertEqual([(row["id"], row["answer"]) for row in rows], [("1", "a"), (2, "b")])
        self.assertEqual(rows[0]["run"], rows[1]["run"])

        generate.reset_mock()
        self.assertEqual(self.run_predictions(generate, resume=True), (0, 2))
        generate.assert_not_called()

    def test_refuses_overwrite_and_mixed_runs(self):
        generate = Mock(return_value="answer")
        self.run_predictions(generate)
        with self.assertRaises(FileExistsError):
            self.run_predictions(generate)
        self.settings["max_edits"] = 1
        with self.assertRaisesRegex(ValueError, "different inputs or settings"):
            self.run_predictions(generate, resume=True)

    def test_duplicate_input_id_fails_before_output(self):
        self.manifest.write_text('{"id": 2, "question": "a"}\n{"id": 2, "question": "b"}\n')
        with self.assertRaisesRegex(ValueError, "duplicate id"):
            self.run_predictions(Mock())
        self.assertFalse(self.predictions.exists())
