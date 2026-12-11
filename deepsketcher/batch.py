"""Run DeepSketcher over a JSONL manifest and write resumable predictions."""

import argparse
import hashlib
import json
from pathlib import Path

from .cli import (
    add_model_arguments,
    generation_options,
    load_model,
    parse_model_options,
)
from .model import final_answer


def parse_rows(lines, path):
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as error:
            raise ValueError(f"{path}:{number}: invalid JSON: {error}") from error
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{number}: expected a JSON object.")
        yield number, row


def read_manifest(path, contents):
    rows = {}
    for number, row in parse_rows(contents.split("\n"), path):
        sample_id = row.get("id")
        valid_id = isinstance(sample_id, str) and bool(sample_id.strip()) or type(sample_id) is int
        if not valid_id:
            raise ValueError(f"{path}:{number}: 'id' must be a nonempty string or an integer.")
        if sample_id in rows:
            raise ValueError(f"{path}:{number}: duplicate id {sample_id!r}.")
        question = row.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"{path}:{number}: expected a nonempty 'question' string.")
        if "image" in row and "images" in row:
            raise ValueError(f"{path}:{number}: use either 'image' or 'images'.")
        images = [row["image"]] if "image" in row else row.get("images", [])
        if not isinstance(images, list) or any(
            not isinstance(image, str) or not image.strip() for image in images
        ):
            raise ValueError(f"{path}:{number}: image paths must be nonempty strings.")
        message = [{"type": "image", "value": path.parent / image} for image in images]
        message.append({"type": "text", "value": question})
        rows[sample_id] = message
    return rows


def completed_predictions(stream, path, rows, run_id):
    results = set()
    ends_with_newline = True
    for number, prediction in parse_rows(stream, path):
        sample_id = prediction.get("id")
        if prediction.get("run") != run_id:
            raise ValueError(f"{path}:{number}: output belongs to different inputs or settings.")
        if (
            type(sample_id) not in (str, int)
            or sample_id not in rows
            or sample_id in results
            or not all(isinstance(prediction.get(key), str) for key in ("response", "answer"))
        ):
            raise ValueError(f"{path}:{number}: invalid or duplicate prediction.")
        results.add(sample_id)
    if stream.tell():
        stream.seek(stream.tell() - 1)
        ends_with_newline = stream.read(1) == b"\n"
    return results, ends_with_newline


def run_batch(input_path, output_path, run_settings, generate, *, resume=False):
    # The lock protects a resumed output from multiple writers.
    import fcntl

    input_path, output_path = Path(input_path).resolve(), Path(output_path).resolve()
    if input_path == output_path or (output_path.exists() and input_path.samefile(output_path)):
        raise ValueError("Input and output must be different files.")

    contents = input_path.read_bytes()
    rows = read_manifest(input_path, contents.decode("utf-8-sig"))
    settings = json.dumps([str(input_path), run_settings], sort_keys=True).encode()
    run_id = hashlib.sha256(contents + b"\0" + settings).hexdigest()
    with output_path.open("a+b" if resume else "x+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stream.seek(0)
        complete, ends_with_newline = completed_predictions(stream, output_path, rows, run_id)
        written = 0
        for sample_id, message in rows.items():
            if sample_id in complete:
                continue
            response = generate(message)
            result = {
                "id": sample_id,
                "answer": final_answer(response),
                "response": response,
                "run": run_id,
            }
            line = json.dumps(result, ensure_ascii=False).encode("utf-8") + b"\n"
            stream.write(line if ends_with_newline else b"\n" + line)
            stream.flush()
            ends_with_newline = True
            written += 1
    return written, len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument("--input", type=Path, required=True, help="JSONL input manifest.")
    parser.add_argument("--output", type=Path, required=True, help="JSONL prediction file.")
    parser.add_argument("--resume", action="store_true", help="Append missing predictions.")
    args = parse_model_options(parser)
    if Path(args.model).is_dir():
        args.model = str(Path(args.model).resolve())
    settings = {
        key: value for key, value in vars(args).items() if key not in {"input", "output", "resume"}
    }
    model = None

    def generate(message):
        nonlocal model
        if model is None:
            model = load_model(args)
        return model.generate_message(message, **generation_options(args))

    try:
        written, total = run_batch(args.input, args.output, settings, generate, resume=args.resume)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(f"Wrote {written} predictions ({total} total) to {args.output}.")


if __name__ == "__main__":
    main()
