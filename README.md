# DeepSketcher

Official repository for **DeepSketcher: Internalizing Visual Manipulation for Multimodal Reasoning** (CVPR 2026 Findings).

DeepSketcher interleaves text reasoning with visual edits. Given an edit request from the language model, its Q-Former updates the current image embeddings and feeds them back into the decoder. [Paper](https://arxiv.org/abs/2509.25866) · [Model weights](https://huggingface.co/Rex1090/DeepSketcher)

## Install

```bash
git clone https://github.com/MiliLab/DeepSketcher.git
cd DeepSketcher
python -m pip install -e .
```

The released checkpoint is approximately 18 GB. For GPU inference, start with one CUDA GPU with at least 24 GB of VRAM. Memory increases with image resolution, generation length, and the number of edits.

## Inference

```bash
deepsketcher --image diagram.png \
  --question "What is the value of angle x? Explain your reasoning." \
  --answer-only
```

`python inference.py` accepts the same arguments. Omit `--answer-only` to keep the generated response and edit requests. Use `--model /path/to/checkpoint` for a local copy, `--revision <commit>` to pin a Hub revision, and `--local-files-only` to use files already on disk. Omit `--image` for a text prompt, or repeat it to send multiple images in order. The latent edit loop applies to single-image prompts. Text-only and multi-image inputs use plain backbone generation.

| Single-image mode | CLI setting | Behavior |
| --- | --- | --- |
| Learned editor | Default | Inserts Q-Former-edited embeddings after a completed edit request. |
| Identity editor | `--editor-mode identity` | Inserts the original image embeddings at each edit request, keeping the interleaved loop. |
| Plain generation | `--max-edits 0` | Runs standard Transformers generation with the DeepSketcher backbone. |

The implementation uses 28 Q-Former attention heads by default, matching the language backbone. The public configuration omits the editor's head count, so `--qformer-heads` is configurable. This implementation still needs a full run on the published weights and a comparison against the paper's scores. The input and decoding setup follows PEARL's Transformers path. [PEARL](https://github.com/MiliLab/PEARL)

### Python API

```python
from deepsketcher import DeepSketcher, final_answer

model = DeepSketcher()
response = model.generate("diagram.png", "How many triangles are there?")
print(final_answer(response))
```

Use `generate_message` with an ordered list of `{"type": "text", "value": "..."}` and `{"type": "image", "value": "image.png"}` parts to interleave text and images.

### JSONL batches

Create a UTF-8 manifest with one example per line. IDs must be unique. Image paths are relative to the manifest directory and may also be absolute.

```jsonl
{"id": "angle-1", "image": "images/diagram.png", "question": "What is the value of angle x?"}
{"id": "compare-2", "images": ["images/a.png", "images/b.png"], "question": "Which plot has the larger maximum?"}
```

```bash
deepsketcher-batch --input samples.jsonl --output predictions.jsonl
deepsketcher-batch --input samples.jsonl --output predictions.jsonl --resume
```

The batch command processes examples one at a time and flushes each prediction. Output rows contain `id`, `answer`, `response`, and a `run` fingerprint of the manifest and settings. Resume uses the same manifest and settings and skips IDs already written. The batch command uses file locking on Linux and macOS.

## Evaluation with VLMEvalKit

Use a Linux CUDA environment for the official VLMEvalKit dependencies. From the DeepSketcher checkout, install VLMEvalKit in the same Python environment.

```bash
git clone https://github.com/open-compass/VLMEvalKit.git ../VLMEvalKit
python -m pip install -e . -e ../VLMEvalKit
```

The launcher registers DeepSketcher within the current evaluation process. VLMEvalKit provides dataset loading, built-in prompts, prediction files, and scoring. [VLMEvalKit documentation](https://github.com/open-compass/VLMEvalKit/blob/main/docs/en/Quickstart.md)

Run inference on one benchmark.

```bash
deepsketcher-eval --vlmevalkit ../VLMEvalKit -- \
  --model DeepSketcher-7B --data MathVision_MINI \
  --mode infer --work-dir ./eval_outputs
```

Run inference on the five public benchmark splits in the paper for both the learned editor and the identity editor.

```bash
deepsketcher-eval --vlmevalkit ../VLMEvalKit -- \
  --config configs/vlmevalkit.json --mode infer --work-dir ./eval_outputs
```

The [example configuration](configs/vlmevalkit.json) uses `MathVerse_MINI_Vision_Only`, `MathVision_MINI`, `MathVista_MINI`, `LogicVista`, and `WeMath`. It stores the extracted answer as the prediction and the full generation in `extra_records`. Edit `model_path`, `revision`, `max_new_tokens`, `max_edits`, and `system_prompt` there to customize the run. The `DeepSketcher-7B-NoEditor` shortcut selects plain generation.

Replace `--mode infer` with `--mode all` to run inference and scoring, or use `--mode eval` with the same work directory to score existing predictions. Judge-backed benchmarks require a judge configured in VLMEvalKit. For example, set `OPENAI_API_KEY` in your environment for an OpenAI judge and pass `--judge <model>` when selecting one explicitly. Keep the dataset variants, generation settings and judge fixed when comparing models. [VLMEvalKit config guide](https://github.com/open-compass/VLMEvalKit/blob/main/docs/en/ConfigSystem.md)

Use one replica per GPU for parallel inference. For example, on two GPUs, run the same evaluation through `torchrun`.

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc-per-node=2 --module deepsketcher.vlmevalkit \
  --vlmevalkit ../VLMEvalKit -- \
  --model DeepSketcher-7B --data MathVision_MINI \
  --mode infer --work-dir ./eval_outputs
```

## Local checks

```bash
python -m unittest discover -s tests
```

The model smoke test uses a synthetic checkpoint and does not download weights.

## Citation

```bibtex
@article{zhang2025deepsketcher,
  title={DeepSketcher: Internalizing Visual Manipulation for Multimodal Reasoning},
  author={Zhang, Chi and Qiu, Haibo and Zhang, Qiming and Zeng, Zhixiong and Ma, Lin and Zhang, Jing},
  journal={arXiv preprint arXiv:2509.25866},
  year={2025}
}
```
