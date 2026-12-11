"""Command-line entry points for single-prompt and JSONL inference."""

import argparse
from pathlib import Path

from .model import DEFAULT_MODEL, DeepSketcher, final_answer


def add_model_arguments(parser):
    parser.add_argument(
        "--model", default=DEFAULT_MODEL, help="Hugging Face model ID or local checkpoint."
    )
    parser.add_argument("--revision", help="Hugging Face revision, tag, or commit.")
    parser.add_argument(
        "--local-files-only", action="store_true", help="Use local or cached files."
    )
    parser.add_argument(
        "--device", help="PyTorch device. Defaults to CUDA if available, CPU otherwise."
    )
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--max-edits", type=int, default=3, help="Set to 0 for plain generation.")
    parser.add_argument("--qformer-heads", type=int, default=28)
    parser.add_argument(
        "--editor-mode",
        choices=["learned", "identity"],
        default="learned",
        help="With identity, reinsert the original image embeddings at each edit request.",
    )
    parser.add_argument("--system-prompt")


def parse_model_options(parser):
    args = parser.parse_args()
    if args.max_new_tokens < 1 or args.max_edits < 0 or args.qformer_heads < 1:
        parser.error(
            "--max-new-tokens and --qformer-heads must be positive; --max-edits must be non-negative."
        )
    return args


def load_model(args):
    return DeepSketcher(
        args.model,
        args.device,
        args.qformer_heads,
        use_editor=args.max_edits > 0,
        revision=args.revision,
        local_files_only=args.local_files_only,
        editor_mode=args.editor_mode,
    )


def generation_options(args):
    return dict(
        max_new_tokens=args.max_new_tokens,
        max_edits=args.max_edits,
        system_prompt=args.system_prompt,
    )


def main():
    parser = argparse.ArgumentParser(description="Answer a question with DeepSketcher.")
    add_model_arguments(parser)
    parser.add_argument(
        "--image",
        type=Path,
        action="append",
        default=[],
        help="Path to an input image. Repeat to attach multiple images.",
    )
    parser.add_argument("--question", required=True, help="Question for the model.")
    parser.add_argument(
        "--answer-only", action="store_true", help="Print the extracted answer when present."
    )
    args = parse_model_options(parser)
    for image in args.image:
        if not image.is_file():
            parser.error(f"image file does not exist: {image}")

    message = [{"type": "image", "value": image} for image in args.image]
    message.append({"type": "text", "value": args.question})
    response = load_model(args).generate_message(message, **generation_options(args))
    print(final_answer(response) if args.answer_only else response)
