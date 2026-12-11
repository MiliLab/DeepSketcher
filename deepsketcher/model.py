"""DeepSketcher model loading and text/image inference."""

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


def prepare_message(message):
    from PIL import Image, ImageOps

    content = []
    images = []
    for part in message:
        kind, value = part["type"], part["value"]
        if kind == "text" and isinstance(value, str):
            content.append({"type": "text", "text": value})
        elif kind == "image":
            if isinstance(value, Image.Image):
                image = ImageOps.exif_transpose(value).convert("RGB")
            else:
                with Image.open(Path(value)) as source:
                    image = ImageOps.exif_transpose(source).convert("RGB")
            images.append(image)
            content.append({"type": "image", "image": image})
        else:
            raise ValueError(f"Expected text or a local image, got message part type {kind!r}.")
    if not content:
        raise ValueError("Expected at least one text or image part.")
    return content, images


class DeepSketcher:
    def __init__(
        self,
        checkpoint=DEFAULT_MODEL,
        device=None,
        qformer_heads=28,
        use_editor=True,
        *,
        revision=None,
        local_files_only=False,
        editor_mode="learned",
    ):
        import torch
        from transformers import (
            AutoConfig,
            AutoProcessor,
            Qwen2_5_VLForConditionalGeneration,
        )

        from .embedding_editor import EmbeddingEditor

        class DeepSketcherBackbone(Qwen2_5_VLForConditionalGeneration):
            # The editor loads these weights directly from the checkpoint shards.
            _keys_to_ignore_on_load_unexpected = [r"^qformer\."]

        if editor_mode not in {"learned", "identity"}:
            raise ValueError("editor_mode must be 'learned' or 'identity'.")

        self.torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        if self.device.type == "cuda" and not torch.cuda.is_bf16_supported():
            dtype = torch.float16

        checkpoint_kwargs = {"revision": revision, "local_files_only": local_files_only}
        config = AutoConfig.from_pretrained(checkpoint, **checkpoint_kwargs)
        if config._commit_hash:
            checkpoint_kwargs["revision"] = config._commit_hash
        self.processor = AutoProcessor.from_pretrained(
            checkpoint, use_fast=True, **checkpoint_kwargs
        )
        self.model, loading_info = DeepSketcherBackbone.from_pretrained(
            checkpoint,
            torch_dtype=dtype,
            device_map={"": self.device},
            config=config,
            use_safetensors=True,
            output_loading_info=True,
            **checkpoint_kwargs,
        )
        if loading_info["missing_keys"]:
            raise ValueError(f"Missing Qwen2.5-VL weights: {loading_info['missing_keys']}")
        self.model.eval()

        self.use_editor = use_editor
        self.editor = None
        if use_editor and editor_mode == "learned":
            self.editor = EmbeddingEditor.from_checkpoint(
                checkpoint, qformer_heads, self.device, dtype, **checkpoint_kwargs
            )

    def generate(self, image, question, *, max_new_tokens=2048, max_edits=3, system_prompt=None):
        """Answer a question about one image, or pass None for a text-only prompt."""
        message = [{"type": "text", "value": question}]
        if image is not None:
            message.insert(0, {"type": "image", "value": image})
        return self.generate_message(
            message, max_new_tokens=max_new_tokens, max_edits=max_edits, system_prompt=system_prompt
        )

    def generate_message(self, message, *, max_new_tokens=2048, max_edits=3, system_prompt=None):
        """Generate from ordered text and local-image parts in one user message."""
        torch = self.torch
        if max_new_tokens < 1 or max_edits < 0:
            raise ValueError("max_new_tokens must be positive and max_edits must be non-negative.")
        content, images = prepare_message(message)
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": content})
        prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(text=[prompt], images=images or None, return_tensors="pt").to(
            self.device
        )

        with torch.inference_mode():
            if not self.use_editor or max_edits == 0 or len(images) != 1:
                sequences = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    return_dict_in_generate=False,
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
                    if self.editor is not None:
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
