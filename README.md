<!-- Allow this file to not have a first line heading -->
<!-- markdownlint-disable-file MD041 no-emphasis-as-heading -->

<!-- inline html -->
<!-- markdownlint-disable-file MD033 -->

<div align="center">

<!--- FIXME: Pick an emoji and name your project! --->
# `📐 DeepSketcher: Internalizing Visual Manipulation for Multimodal Reasoning`

<!--- FIXME: Write short catchy description/tagline of project --->


<!--- FIXME: Update crate, repo and CI workflow names here! Remove any that are not relevant --->
<a target="_blank" href="http://arxiv.org/abs/2509.25866">
<img style="height:22pt" src="https://img.shields.io/badge/-Paper-red?style=flat&logo=arxiv"></a>
<a target="_blank" href="https://huggingface.co/Rex1090/DeepSketcher">
<img style="height:22pt" src="https://img.shields.io/badge/-🤗%20Demo-yellow?style=flat"></a>
<br>


</div>

## Inference

The inference script follows the Transformers chat and image preprocessing
workflow used by [PEARL](https://github.com/MiliLab/PEARL). Pass a local image and
a question to run [the published DeepSketcher checkpoint](https://huggingface.co/Rex1090/DeepSketcher).
The checkpoint is approximately 18 GB. A CUDA GPU with at least 24 GB of VRAM
is recommended for the default settings.

```bash
pip install -r requirements.txt

python inference.py \
  --image diagram.png \
  --question "What is the value of angle x? Explain your reasoning." \
  --answer-only
```

Use `--model /path/to/checkpoint` with a local copy of the checkpoint files.
Omit `--answer-only` to print the full generated response, including any
visual edit requests. Use `--max-edits 0` for plain Qwen2.5-VL generation
with the same checkpoint.

The editor path pools the action token states, updates the current image
embeddings with the checkpoint's Q-Former, and inserts the edited embeddings
into the decoder's KV cache. This implementation inserts a visual block after
each completed edit request. It uses 28 Q-Former attention heads by default
to match the language backbone. The checkpoint does not specify the editor's
head count; use `--qformer-heads` to override it. The full editor path has not
been validated against the paper's benchmark results.
