"""Run single-image DeepSketcher inference with a local or Hugging Face checkpoint."""

import argparse
import re
from pathlib import Path

DEFAULT_MODEL = "Rex1090/DeepSketcher"


def final_answer(response):
    answers = re.findall(r"<ANSWER>\s*(.*?)\s*</ANSWER>", response, flags=re.DOTALL)
    if answers and answers[-1]:
        return answers[-1]

    start = response.rfind(r"\boxed{")
    if start >= 0:
        start += len(r"\boxed{")
        depth = 1
        for index, char in enumerate(response[start:], start):
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return response[start:index].strip()
    return response.strip()


class DeepSketcher:
    def __init__(self, checkpoint=DEFAULT_MODEL, device=None, qformer_heads=28, use_editor=True):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        from embedding_editor import EmbeddingEditor

        class DeepSketcherBackbone(Qwen2_5_VLForConditionalGeneration):
            # The editor loads these weights directly from the checkpoint shards.
            _keys_to_ignore_on_load_unexpected = [r"^qformer\."]

        self.torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        if self.device.type == "cuda" and not torch.cuda.is_bf16_supported():
            dtype = torch.float16

        self.processor = AutoProcessor.from_pretrained(checkpoint, use_fast=True)
        self.model, loading_info = DeepSketcherBackbone.from_pretrained(
            checkpoint,
            torch_dtype=dtype,
            device_map={"": self.device},
            use_safetensors=True,
            output_loading_info=True,
        )
        if loading_info["missing_keys"]:
            raise ValueError(f"Missing Qwen2.5-VL weights: {loading_info['missing_keys']}")
        self.model.eval()

        self.editor = None
        if use_editor:
            self.editor = EmbeddingEditor.from_checkpoint(
                checkpoint, qformer_heads, self.device, dtype
            )

    def generate(self, image, question, *, max_new_tokens=2048, max_edits=3, system_prompt=None):
        torch = self.torch
        if max_new_tokens < 1 or max_edits < 0:
            raise ValueError("max_new_tokens must be positive and max_edits must be non-negative.")
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append(
            {
                "role": "user",
                "content": [{"type": "image", "image": image}, {"type": "text", "text": question}],
            }
        )
        prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(text=[prompt], images=[image], return_tensors="pt").to(self.device)

        with torch.inference_mode():
            if self.editor is None or max_edits == 0:
                sequences = self.model.generate(
                    **inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True
                )
                tokens = sequences[0, inputs.input_ids.shape[1] :]
                eos = self.model.generation_config.eos_token_id
                if len(tokens) and tokens[-1].item() in (eos if isinstance(eos, list) else [eos]):
                    tokens = tokens[:-1]
            else:
                tokens = self._generate_with_edits(inputs, max_new_tokens, max_edits)
        return self.processor.tokenizer.decode(
            tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False
        ).strip()

    def _generate_with_edits(self, inputs, max_new_tokens, max_edits):
        torch = self.torch
        model = self.model
        config = model.config
        tokenizer = self.processor.tokenizer
        tool_start, tool_end = tokenizer.convert_tokens_to_ids(["<tool_call>", "</tool_call>"])
        if any(token in (None, tokenizer.unk_token_id) for token in (tool_start, tool_end)):
            raise ValueError("The tokenizer is missing DeepSketcher's tool-call tokens.")
        eos = model.generation_config.eos_token_id
        stop_ids = set(eos if isinstance(eos, list) else [eos])
        image_grid = inputs.image_grid_thw
        (visual,) = model.get_image_features(inputs.pixel_values, image_grid)

        embed = model.get_input_embeddings()
        prompt_embeddings = embed(inputs.input_ids)
        image_mask = inputs.input_ids == config.image_token_id
        if image_mask.sum().item() != len(visual):
            raise ValueError("The image placeholders do not match the encoded image.")
        prompt_embeddings[image_mask] = visual.to(prompt_embeddings)
        positions, _ = model.model.get_rope_index(inputs.input_ids, image_grid_thw=image_grid)

        # Precompute relative positions for an edited image at the same resolution.
        block_ids = [config.vision_start_token_id] + [config.image_token_id] * len(visual)
        block_ids.append(config.vision_end_token_id)
        block_ids = inputs.input_ids.new_tensor([block_ids])
        block_positions, _ = model.model.get_rope_index(block_ids, image_grid_thw=image_grid)
        boundary_embeddings = embed(block_ids[:, [0, -1]])

        decoder = model.get_decoder()
        output = decoder(inputs_embeds=prompt_embeddings, position_ids=positions, use_cache=True)
        next_position = positions.amax() + 1
        generated = []
        action_states = None
        for _ in range(max_new_tokens):
            scores = model.lm_head(output.last_hidden_state[:, -1]).squeeze(0)
            # Image tokens are inserted with continuous embeddings after a tool call.
            scores[
                [
                    config.vision_start_token_id,
                    config.vision_end_token_id,
                    config.image_token_id,
                    config.video_token_id,
                ]
            ] = -torch.inf
            if max_edits == 0 or action_states is not None:
                scores[tool_start] = -torch.inf
            if action_states is None:
                scores[tool_end] = -torch.inf

            next_token = scores.argmax()
            token = next_token.item()
            if token in stop_ids:
                break
            generated.append(token)
            text_positions = next_position.reshape(1, 1, 1).expand(3, 1, 1)
            output = decoder(
                input_ids=next_token.reshape(1, 1),
                position_ids=text_positions,
                past_key_values=output.past_key_values,
                use_cache=True,
            )
            next_position = next_position + 1

            if token == tool_start:
                action_states = []
            elif token == tool_end:
                if action_states:
                    visual = self.editor(visual, torch.stack(action_states))
                    edited_block = torch.cat(
                        (
                            boundary_embeddings[:, :1],
                            visual.unsqueeze(0),
                            boundary_embeddings[:, 1:],
                        ),
                        dim=1,
                    )
                    output = decoder(
                        inputs_embeds=edited_block,
                        position_ids=block_positions + next_position,
                        past_key_values=output.past_key_values,
                        use_cache=True,
                    )
                    next_position = next_position + block_positions.amax() + 1
                    max_edits -= 1
                action_states = None
            elif action_states is not None:
                action_states.append(output.last_hidden_state[0, -1])

        return generated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", default=DEFAULT_MODEL, help="Hugging Face model ID or local checkpoint."
    )
    parser.add_argument("--image", type=Path, required=True, help="Path to an input image.")
    parser.add_argument("--question", required=True, help="Question about the image.")
    parser.add_argument(
        "--device", help="PyTorch device. Defaults to CUDA if available, CPU otherwise."
    )
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument(
        "--max-edits", type=int, default=3, help="Set to 0 for plain text generation."
    )
    parser.add_argument("--qformer-heads", type=int, default=28)
    parser.add_argument("--system-prompt")
    parser.add_argument(
        "--answer-only", action="store_true", help="Print the extracted answer when present."
    )
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error(f"image file does not exist: {args.image}")
    if args.max_new_tokens < 1 or args.max_edits < 0 or args.qformer_heads < 1:
        parser.error(
            "--max-new-tokens and --qformer-heads must be positive; --max-edits must be non-negative."
        )

    from PIL import Image, ImageOps

    with Image.open(args.image) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    model = DeepSketcher(args.model, args.device, args.qformer_heads, use_editor=args.max_edits > 0)
    response = model.generate(
        image,
        args.question,
        max_new_tokens=args.max_new_tokens,
        max_edits=args.max_edits,
        system_prompt=args.system_prompt,
    )
    print(final_answer(response) if args.answer_only else response)


if __name__ == "__main__":
    main()
