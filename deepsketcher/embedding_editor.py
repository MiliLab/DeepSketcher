"""Checkpoint-backed Q-Former for editing Qwen visual embeddings."""

import json
from contextlib import ExitStack

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F
from transformers.utils.hub import cached_file


class Attention(nn.Module):
    def __init__(self, width, context_width, heads, eps):
        super().__init__()
        self.heads = heads
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(context_width, width)
        self.value = nn.Linear(context_width, width)
        self.dense = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width, eps=eps)

    def forward(self, query, context):
        q = self.query(query).unflatten(-1, (self.heads, -1)).transpose(1, 2)
        k = self.key(context).unflatten(-1, (self.heads, -1)).transpose(1, 2)
        v = self.value(context).unflatten(-1, (self.heads, -1)).transpose(1, 2)
        update = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)
        return self.norm(query + self.dense(update))


class EditorLayer(nn.Module):
    def __init__(self, width, action_width, intermediate_width, heads, eps, cross_attention):
        super().__init__()
        self.attention = Attention(width, width, heads, eps)
        self.cross_attention = (
            Attention(width, action_width, heads, eps) if cross_attention else None
        )
        self.up = nn.Linear(width, intermediate_width)
        self.down = nn.Linear(intermediate_width, width)
        self.norm = nn.LayerNorm(width, eps=eps)

    def forward(self, visual, action):
        visual = self.attention(visual, visual)
        if self.cross_attention is not None:
            visual = self.cross_attention(visual, action)
        return self.norm(visual + self.down(F.gelu(self.up(visual))))


class EmbeddingEditor(nn.Module):
    def __init__(self, width, action_width, intermediate_width, heads, cross_layers):
        super().__init__()
        self.input_norm = nn.LayerNorm(width, eps=1e-12)
        self.layers = nn.ModuleList(
            EditorLayer(width, action_width, intermediate_width, heads, 1e-12, cross_attention)
            for cross_attention in cross_layers
        )

    def forward(self, visual, action):
        # Pool across action tokens, preserving the language model's feature dimension.
        action = F.adaptive_avg_pool1d(action.T.unsqueeze(0).float(), 32)
        action = action.transpose(1, 2).to(visual)
        visual = self.input_norm(visual.unsqueeze(0))
        for layer in self.layers:
            visual = layer(visual, action)
        return visual.squeeze(0)

    @classmethod
    def from_checkpoint(cls, checkpoint, heads, device, dtype, **checkpoint_kwargs):
        if heads < 1:
            raise ValueError("The number of Q-Former attention heads must be positive.")
        index_path = cached_file(checkpoint, "model.safetensors.index.json", **checkpoint_kwargs)
        with open(index_path, encoding="utf-8") as file:
            index = json.load(file)["weight_map"]
        weights = {
            key: shard
            for key, shard in index.items()
            if key.startswith("qformer.") and key != "qformer.embeddings.position_ids"
        }
        if not weights:
            raise ValueError("The checkpoint contains no Q-Former editor weights.")

        with ExitStack() as stack:
            files = {
                shard: stack.enter_context(
                    safe_open(cached_file(checkpoint, shard, **checkpoint_kwargs), framework="pt")
                )
                for shard in sorted(set(weights.values()))
            }

            def shape(key):
                return files[weights[key]].get_slice(key).get_shape()

            prefix = "qformer.encoder.layer."
            layer_ids = sorted(
                {int(key.split(".")[3]) for key in weights if key.startswith(prefix)}
            )
            if not layer_ids or layer_ids != list(range(len(layer_ids))):
                raise ValueError("Expected consecutive Q-Former layers in the checkpoint.")
            cross_layers = [
                f"{prefix}{index}.crossattention.self.key.weight" in weights for index in layer_ids
            ]
            if not any(cross_layers):
                raise ValueError("The Q-Former checkpoint contains no cross-attention layers.")
            (width,) = shape("qformer.embeddings.LayerNorm.weight")
            intermediate_width, _ = shape(f"{prefix}0.intermediate_query.dense.weight")
            cross_layer = cross_layers.index(True)
            _, action_width = shape(f"{prefix}{cross_layer}.crossattention.self.key.weight")
            if width % heads:
                raise ValueError(
                    f"Q-Former width {width} is not divisible by {heads} attention heads."
                )

            with torch.device("meta"):
                editor = cls(width, action_width, intermediate_width, heads, cross_layers)

            state = {
                editor_parameter(key): files[shard].get_tensor(key).to(device=device, dtype=dtype)
                for key, shard in weights.items()
            }
            editor.load_state_dict(state, strict=True, assign=True)
        return editor.eval()


def editor_parameter(key):
    if key.startswith("qformer.embeddings.LayerNorm."):
        return key.replace("qformer.embeddings.LayerNorm.", "input_norm.", 1)

    key = key.replace("qformer.encoder.layer.", "layers.", 1)
    for source, target in (
        (".crossattention.", ".cross_attention."),
        (".self.", "."),
        (".output.LayerNorm.", ".norm."),
        (".output.dense.", ".dense."),
        (".intermediate_query.dense.", ".up."),
        (".output_query.dense.", ".down."),
        (".output_query.LayerNorm.", ".norm."),
    ):
        key = key.replace(source, target)
    return key
