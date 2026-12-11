import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    Qwen2_5_VLConfig,
    Qwen2_5_VLForConditionalGeneration,
    Qwen2_5_VLProcessor,
    Qwen2TokenizerFast,
    Qwen2VLImageProcessor,
    Qwen2VLVideoProcessor,
)

from deepsketcher import DeepSketcher, final_answer
from deepsketcher.embedding_editor import EmbeddingEditor, editor_parameter


def write_checkpoint(local):
    vocab = dict(
        zip(
            (
                "<unk>",
                "<|im_end|>",
                "<|image_pad|>",
                "<|vision_start|>",
                "<|vision_end|>",
                "<|video_pad|>",
                "<tool_call>",
                "</tool_call>",
                "highlight",
                "<ANSWER>",
                "</ANSWER>",
                "42",
                "Question",
                "assistant",
            ),
            range(14),
        )
    )
    config = Qwen2_5_VLConfig(
        vision_config=dict(
            depth=1,
            hidden_size=32,
            intermediate_size=64,
            num_heads=4,
            out_hidden_size=32,
            patch_size=14,
            spatial_merge_size=2,
            temporal_patch_size=2,
            window_size=56,
            fullatt_block_indexes=[0],
        ),
        text_config=dict(
            vocab_size=16,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
            rope_scaling={"rope_type": "default", "mrope_section": [1, 1, 2]},
            bos_token_id=0,
            eos_token_id=1,
            pad_token_id=0,
        ),
        image_token_id=2,
        vision_start_token_id=3,
        vision_end_token_id=4,
        video_token_id=5,
    )
    model = Qwen2_5_VLForConditionalGeneration(config)
    model.generation_config.eos_token_id = 1
    model.generation_config.pad_token_id = 0

    bt = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    bt.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = Qwen2TokenizerFast(
        tokenizer_object=bt,
        unk_token="<unk>",
        pad_token="<unk>",
        eos_token="<|im_end|>",
        additional_special_tokens=list(vocab)[2:8] + ["<ANSWER>", "</ANSWER>"],
    )
    processor = Qwen2_5_VLProcessor(
        image_processor=Qwen2VLImageProcessor(min_pixels=56**2, max_pixels=56**2),
        tokenizer=tokenizer,
        video_processor=Qwen2VLVideoProcessor(),
        chat_template=(
            "{% for message in messages %}{% for part in message.content %}"
            "{% if part.type == 'image' %}<|vision_start|><|image_pad|><|vision_end|>"
            "{% else %}{{ part.text }} {% endif %}{% endfor %}{% endfor %} assistant"
        ),
    )

    model.save_pretrained(local)
    processor.save_pretrained(local)
    (local / "video_preprocessor_config.json").unlink(missing_ok=True)
    # Match the legacy naming of the published backbone and editor checkpoint.
    backbone = load_file(local / "model.safetensors")
    renamed = {
        key.replace("model.language_model.", "model.").replace("model.visual.", "visual."): value
        for key, value in backbone.items()
    }
    editor = EmbeddingEditor(32, 32, 64, 4, [True, False]).eval()
    state = editor.state_dict()
    qformer = {"qformer.embeddings.position_ids": torch.arange(32).unsqueeze(0)}
    for parameter in ("weight", "bias"):
        key = "qformer.embeddings.LayerNorm." + parameter
        qformer[key] = state[editor_parameter(key)]
    for layer in range(2):
        layer_keys = ["intermediate_query.dense", "output_query.dense", "output_query.LayerNorm"]
        for attention in ["attention", "crossattention"] if layer == 0 else ["attention"]:
            layer_keys.extend(
                f"{attention}.{name}"
                for name in (
                    "self.query",
                    "self.key",
                    "self.value",
                    "output.dense",
                    "output.LayerNorm",
                )
            )
        for name in layer_keys:
            for parameter in ("weight", "bias"):
                key = f"qformer.encoder.layer.{layer}.{name}.{parameter}"
                qformer[key] = state[editor_parameter(key)]
    assert len(state) == len(qformer) - 1
    save_file(renamed, local / "backbone.safetensors", metadata={"format": "pt"})
    save_file(qformer, local / "qformer.safetensors", metadata={"format": "pt"})
    (local / "model.safetensors").unlink()
    (local / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 0},
                "weight_map": {
                    **dict.fromkeys(renamed, "backbone.safetensors"),
                    **dict.fromkeys(qformer, "qformer.safetensors"),
                },
            }
        )
    )
    # Qwen's legacy config places its language settings at the root.
    saved_config = json.loads((local / "config.json").read_text())
    saved_config.update(
        {
            key: value
            for key, value in saved_config.pop("text_config").items()
            if key
            not in {
                "model_type",
                "vision_config",
                "image_token_id",
                "video_token_id",
                "vision_start_token_id",
                "vision_end_token_id",
            }
        }
    )
    (local / "config.json").write_text(json.dumps(saved_config))
    return state


class ScriptedHead(torch.nn.Module):
    def __init__(self, tokens):
        super().__init__()
        self.tokens = iter(tokens)

    def forward(self, hidden):
        scores = hidden.new_zeros((*hidden.shape[:-1], 16))
        scores[..., next(self.tokens)] = 10
        return scores


class ModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.checkpoint = tmp.name
        cls.state = write_checkpoint(Path(tmp.name))
        cls.image = Image.new("RGB", (56, 56))

    def load(self, **kwargs):
        return DeepSketcher(
            self.checkpoint, "cpu", qformer_heads=4, local_files_only=True, **kwargs
        )

    def test_plain_generation_handles_zero_one_or_two_images(self):
        model = self.load(use_editor=False)
        for images in ([], [self.image], [self.image, self.image]):
            with self.subTest(images=len(images)):
                message = [{"type": "image", "value": image} for image in images]
                message.append({"type": "text", "value": "Question"})
                self.assertIsInstance(model.generate_message(message, max_new_tokens=2), str)

    def test_learned_editor_loads_shards_and_inserts_visual_block(self):
        model = self.load()
        for key, value in self.state.items():
            torch.testing.assert_close(model.editor.state_dict()[key], value)
        visits = []

        def record(_module, inputs, output):
            visits.append((inputs[0].shape, inputs[1].shape, output.shape))

        model.editor.register_forward_hook(record)
        self.check_edit_path(model)
        self.assertEqual(visits, [((4, 32), (1, 32), (4, 32))])

    def test_identity_editor_reuses_the_initial_image_features(self):
        model = self.load(editor_mode="identity")
        self.assertIsNone(model.editor)
        decoder_calls = []

        def record(_module, _args, kwargs):
            if "inputs_embeds" in kwargs:
                decoder_calls.append(kwargs["inputs_embeds"])

        model.model.get_decoder().register_forward_pre_hook(record, with_kwargs=True)
        self.check_edit_path(model)
        self.assertEqual(len(decoder_calls), 2)
        torch.testing.assert_close(decoder_calls[1][:, 1:-1], decoder_calls[0][:, 1:5])

    def check_edit_path(self, model):
        model.model.lm_head = ScriptedHead([6, 8, 7, 9, 11, 10, 1])
        response = model.generate(self.image, "Question", max_new_tokens=10, max_edits=1)
        self.assertIn("<tool_call>", response)
        self.assertEqual(final_answer(response), "42")
