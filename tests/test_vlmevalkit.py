import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from textwrap import dedent


class LauncherTest(unittest.TestCase):
    def test_launcher_registers_models_and_passes_through_runner_arguments(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            kit = root / "vlmevalkit"
            vlm = kit / "vlmeval" / "vlm"
            vlm.mkdir(parents=True)
            (vlm.parent / "__init__.py").touch()
            (vlm / "__init__.py").touch()
            (vlm / "base.py").write_text("class BaseModel: pass\n", encoding="utf-8")
            (kit / "run.py").write_text(
                dedent("""
                    import json
                    import sys
                    from unittest.mock import patch

                    import vlmeval.vlm

                    supported_VLM = {}
                    loaded_environment = False

                    def load_env():
                        global loaded_environment
                        loaded_environment = True

                    def main():
                        assert loaded_environment
                        from deepsketcher import vlmevalkit_model

                        with patch.object(vlmevalkit_model, "DeepSketcher") as core:
                            core.return_value.generate_message.return_value = "<ANSWER>3</ANSWER>"
                            adapter = vlmeval.vlm.DeepSketcherChat(return_trace=True)
                            core.assert_not_called()
                            message = [{"type": "text", "value": "Question"}]
                            prediction = adapter.generate_inner(message)
                            supported_VLM["DeepSketcher-7B-NoEditor"]().generate_inner(message)
                            assert core.call_args.kwargs["use_editor"] is False
                            supported_VLM["DeepSketcher-7B-Identity"]().generate_inner(message)
                            assert core.call_args.kwargs["editor_mode"] == "identity"
                        print(json.dumps({"argv": sys.argv[1:], "prediction": prediction}))
                """),
                encoding="utf-8",
            )
            flags = ["--data", "MathVision_MINI", "--mode", "infer"]
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "deepsketcher.vlmevalkit",
                    "--vlmevalkit",
                    str(kit),
                    "--",
                    *flags,
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            report = json.loads(result.stdout)
            self.assertEqual(report["argv"], flags)
            self.assertEqual(
                report["prediction"],
                {"prediction": "3", "extra_records": {"response": "<ANSWER>3</ANSWER>"}},
            )
