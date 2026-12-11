"""Launch VLMEvalKit with DeepSketcher registered for the current process."""

import argparse
import importlib.util
import sys
from functools import partial
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Pass VLMEvalKit arguments after --. Use -- --help for upstream options.",
    )
    parser.add_argument("--vlmevalkit", type=Path, required=True, help="VLMEvalKit checkout path.")
    parser.add_argument("args", nargs=argparse.REMAINDER, help="Arguments for VLMEvalKit run.py.")
    options = parser.parse_args()
    checkout = options.vlmevalkit.resolve()
    script = checkout / "run.py"
    if not script.is_file() or not (checkout / "vlmeval" / "__init__.py").is_file():
        parser.error(f"expected a VLMEvalKit source checkout at {checkout}")
    arguments = options.args
    if arguments[:1] == ["--"]:
        arguments = arguments[1:]
    if not arguments:
        arguments = ["--help"]

    sys.path.insert(0, str(checkout))
    sys.argv = [str(script), *arguments]
    # Execute the runner's imports first so it can set CUDA_VISIBLE_DEVICES before importing torch.
    spec = importlib.util.spec_from_file_location("_deepsketcher_kit_run", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    import vlmeval.vlm

    from .vlmevalkit_model import DeepSketcherChat

    vlmeval.vlm.DeepSketcherChat = DeepSketcherChat
    module.supported_VLM["DeepSketcher-7B"] = partial(DeepSketcherChat)
    module.supported_VLM["DeepSketcher-7B-Identity"] = partial(
        DeepSketcherChat, editor_mode="identity"
    )
    module.supported_VLM["DeepSketcher-7B-NoEditor"] = partial(DeepSketcherChat, max_edits=0)
    module.load_env()
    module.main()


if __name__ == "__main__":
    main()
