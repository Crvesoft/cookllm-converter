"""Dynamic-geometry Qwen3.5/3.6/3.8 Dense GGUF recipe (0.8B / 2B / 4B / 9B / 27B).

Wraps upstream `tools.convert.gguf_blocks` helpers without patching upstream files, so CookLLM's
standalone converter bundle stays cleanly synced with `iamwavecut/ninfer-all` HEAD while keeping
full support for smaller Qwen3.5 dense checkpoints alongside 27B.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from tools.convert import gguf_blocks as gb
from tools.convert.methods import cast_direct, grouped_absmax, import_encoded
from tools.convert.official_recipes import Q8
from tools.convert.sources.gguf import TYPE_BF16, GGUFFile
from tools.convert.sources.logical import LogicalSource, array_source
from tools.convert.ternary import rows


@dataclass(frozen=True)
class DenseGeometry:
    hidden: int
    intermediate: int
    vocabulary: int
    layers: int
    attention_heads: int
    kv_heads: int
    attention_dim: int
    key_heads: int
    value_heads: int
    head_dim: int
    taps: int
    tied: bool

    @classmethod
    def from_config(cls, config: dict) -> DenseGeometry:
        if "num_experts" in config:
            raise ValueError("the dense GGUF recipe does not accept MoE weights")
        result = cls(
            *(
                config[k]
                for k in (
                    "hidden_size",
                    "intermediate_size",
                    "vocab_size",
                    "num_hidden_layers",
                    "num_attention_heads",
                    "num_key_value_heads",
                    "head_dim",
                    "linear_num_key_heads",
                    "linear_num_value_heads",
                    "linear_key_head_dim",
                    "linear_conv_kernel_dim",
                    "tie_word_embeddings",
                )
            )
        )
        if (
            any(type(v) is not int or v <= 0 for v in tuple(vars(result).values())[:-1])
            or type(result.tied) is not bool
            or config["linear_value_head_dim"] != result.head_dim
            or result.value_heads % result.key_heads
            or result.attention_heads % result.kv_heads
            or result.attention_dim != 256
            or result.head_dim != 128
            or result.taps != 4
            or (result.attention_heads, result.kv_heads) not in ((8, 2), (16, 4), (24, 4))
            or result.hidden % 128
            or result.key_heads != 16
            or result.value_heads not in (16, 32, 48)
            or config["layer_types"]
            != [
                "full_attention" if result.full_attention(i) else "linear_attention"
                for i in range(result.layers)
            ]
        ):
            raise ValueError("invalid dense GGUF head geometry or layer layout")
        return result

    @property
    def query_rows(self) -> int:
        return self.attention_heads * self.attention_dim

    @property
    def kv_rows(self) -> int:
        return self.kv_heads * self.attention_dim

    @property
    def key_dim(self) -> int:
        return self.key_heads * self.head_dim

    @property
    def value_dim(self) -> int:
        return self.value_heads * self.head_dim

    @staticmethod
    def full_attention(layer: int) -> bool:
        return (layer + 1) % 4 == 0

    def expected_header(self) -> dict:
        return {
            "general.architecture": "qwen35",
            **{
                "qwen35." + key: value
                for key, value in {
                    "embedding_length": self.hidden,
                    "feed_forward_length": self.intermediate,
                    "attention.head_count": self.attention_heads,
                    "attention.head_count_kv": self.kv_heads,
                    "attention.key_length": self.attention_dim,
                    "attention.value_length": self.attention_dim,
                    "ssm.conv_kernel": self.taps,
                    "ssm.state_size": self.head_dim,
                    "ssm.group_count": self.key_heads,
                    "ssm.time_step_rank": self.value_heads,
                    "ssm.inner_size": self.value_dim,
                    "full_attention_interval": 4,
                }.items()
            },
        }

    def untile(self, array: np.ndarray, head_dim: int) -> np.ndarray:
        if array.shape[0] != self.value_heads * head_dim:
            raise ValueError("GDN value-head row count differs from config")
        per_key = self.value_heads // self.key_heads
        heads = np.arange(self.value_heads)
        indices = (heads % per_key) * self.key_heads + heads // per_key
        return np.ascontiguousarray(
            array.reshape(self.value_heads, head_dim, *array.shape[1:])[indices].reshape(array.shape)
        )

    def untiled_rows(self, base: int):
        per_key = self.value_heads // self.key_heads

        def select(begin: int, end: int) -> np.ndarray:
            r = np.arange(begin, end, dtype=np.int64)
            heads, lanes = r // self.head_dim, r % self.head_dim
            return (
                base
                + ((heads % per_key) * self.key_heads + heads // per_key) * self.head_dim
                + lanes
            )

        return select

    def attention_rows(self, gate: bool):
        d = self.attention_dim

        def select(begin: int, end: int) -> np.ndarray:
            r = np.arange(begin, end, dtype=np.int64)
            return (r // d) * 2 * d + (d if gate else 0) + r % d

        return select


def _direct(values: np.ndarray, dtype: torch.dtype, label: str) -> LogicalSource:
    return array_source(torch.from_numpy(np.ascontiguousarray(values)).to(dtype), label)


def _norm(gguf: GGUFFile, tensor: str, zero_centred: bool) -> LogicalSource:
    values = gguf.read_direct(tensor).astype(np.float32)
    if zero_centred:
        values = values - 1.0
    return _direct(values, torch.bfloat16, tensor)


def _gdn_control_source(gguf: GGUFFile, tensor: str, geom: DenseGeometry) -> LogicalSource:
    info = gguf.info(tensor)
    if info.type_id == TYPE_BF16:
        words = gguf.read_rows(tensor, np.arange(geom.value_heads, dtype=np.int64))
        grouped = geom.untile(words, 1)
        return array_source(torch.from_numpy(grouped).view(torch.bfloat16), tensor)
    if info.type_id == 8:
        blocks = gguf.read_rows(tensor, np.arange(geom.value_heads, dtype=np.int64))
        values = gb.dequantize_q8_0(blocks).numpy()
        return _direct(geom.untile(values, 1), torch.bfloat16, tensor)
    raise ValueError(f"{tensor}: unsupported GDN control format {info.type_name}")


def _head_source(
    gguf: GGUFFile, geom: DenseGeometry, vocabulary: int
) -> tuple[LogicalSource, bool]:
    tensor = "token_embd.weight" if geom.tied or "output.weight" not in gguf.tensors else "output.weight"
    shape = (gb.padded_rows(vocabulary), geom.hidden)
    if gguf.info(tensor).type_id == TYPE_BF16:
        return gb.bf16_source(gguf, tensor, shape, stored_rows=vocabulary), False
    return gb.block_source(gguf, tensor, shape, rows(), stored_rows=vocabulary), True


def _attention(gguf: GGUFFile, g: str, a: str, geom: DenseGeometry):
    q_shape, kv_shape = (geom.query_rows, geom.hidden), (geom.kv_rows, geom.hidden)
    encoded = {
        a + "query": gb.block_source(gguf, g + "attn_q.weight", q_shape, geom.attention_rows(False)),
        a + "gate": gb.block_source(gguf, g + "attn_q.weight", q_shape, geom.attention_rows(True)),
        a + "key": gb.block_source(gguf, g + "attn_k.weight", kv_shape, rows()),
        a + "value": gb.block_source(gguf, g + "attn_v.weight", kv_shape, rows()),
        a + "output": gb.block_source(
            gguf, g + "attn_output.weight", (geom.hidden, geom.query_rows), rows()
        ),
    }
    direct = {
        a + "query_norm": _norm(gguf, g + "attn_q_norm.weight", True),
        a + "key_norm": _norm(gguf, g + "attn_k_norm.weight", True),
    }
    return encoded, direct


def _layer(gguf: GGUFFile, g: str, p: str, geom: DenseGeometry):
    encoded = {
        p + "mlp/gate": gb.block_source(gguf, g + "ffn_gate.weight", (geom.intermediate, geom.hidden), rows()),
        p + "mlp/up": gb.block_source(gguf, g + "ffn_up.weight", (geom.intermediate, geom.hidden), rows()),
        p + "mlp/down": gb.block_source(gguf, g + "ffn_down.weight", (geom.hidden, geom.intermediate), rows()),
    }
    direct = {
        p + "input_norm": _norm(gguf, g + "attn_norm.weight", True),
        p + "post_attention_norm": _norm(gguf, g + "post_attention_norm.weight", True),
    }
    return encoded, direct


def qwen3_5_dense_gguf(model, recipe, sources):
    """Dynamic-geometry Qwen3.5/3.6/3.8 dense GGUF recipe (0.8B / 2B / 4B / 9B / 27B)."""

    geom = DenseGeometry.from_config(model.config)
    if geom.hidden == 5120 and geom.layers == 64:
        gb.qwen3_8_27b_gguf(model, recipe, sources)
        return

    gguf = sources["gguf"]
    if not isinstance(gguf, GGUFFile):
        raise ValueError("--source gguf must name the model's .gguf file")
    for key, expected in geom.expected_header().items():
        if gguf.kv.get(key) != expected:
            raise ValueError(f"{gguf.path}: {key} = {gguf.kv.get(key)!r}, expected {expected!r}")

    vocabulary = gb.stored_vocabulary(gguf)
    if geom.vocabulary != vocabulary:
        gb.check_vocabulary(model, gguf, vocabulary)

    mtp = "mtp" in model.components and "mtp" not in sources
    if mtp and f"blk.{geom.layers}.nextn.eh_proj.weight" not in gguf.tensors:
        raise ValueError(f"{gguf.path}: the MTP component needs blk.{geom.layers}.nextn.* tensors")

    gb._companions(model, recipe, sources)
    if "mtp" in model.components and not mtp:
        for name, parameter in model.parameters.items():
            if name.startswith("mtp/") and parameter.projection:
                recipe.assign(name, format=Q8, method=grouped_absmax)

    encoded: dict[str, LogicalSource] = {
        "text/token_embedding": gb.block_source(
            gguf,
            "token_embd.weight",
            (gb.padded_rows(vocabulary), geom.hidden),
            rows(),
            stored_rows=vocabulary,
        ),
    }
    direct: dict[str, LogicalSource] = {"text/final_norm": _norm(gguf, "output_norm.weight", True)}
    if not geom.tied:
        head, stored_blocks = _head_source(gguf, geom, vocabulary)
        (encoded if stored_blocks else direct)["text/output_head"] = head

    input_cols = gb.tiled_input_columns(geom.key_heads, geom.value_heads, geom.head_dim)
    for layer in range(geom.layers):
        g, p = f"blk.{layer}.", f"text/layers/{layer}/"
        e, d = _layer(gguf, g, p, geom)
        encoded |= e
        direct |= d
        if geom.full_attention(layer):
            e, d = _attention(gguf, g, p + "attention/", geom)
            encoded |= e
            direct |= d
            continue
        n = p + "gdn/"
        qkv = g + "attn_qkv.weight"
        encoded[n + "query"] = gb.block_source(gguf, qkv, (geom.key_dim, geom.hidden), rows())
        encoded[n + "key"] = gb.block_source(gguf, qkv, (geom.key_dim, geom.hidden), rows(geom.key_dim))
        encoded[n + "value"] = gb.block_source(
            gguf, qkv, (geom.value_dim, geom.hidden), geom.untiled_rows(2 * geom.key_dim)
        )
        encoded[n + "z"] = gb.block_source(
            gguf, g + "attn_gate.weight", (geom.value_dim, geom.hidden), geom.untiled_rows(0)
        )
        encoded[n + "output"] = gb.block_source(
            gguf, g + "ssm_out.weight", (geom.hidden, geom.value_dim), rows(), input_cols
        )
        for role, tensor in (("a_projection", "ssm_alpha.weight"), ("b_projection", "ssm_beta.weight")):
            direct[n + role] = _gdn_control_source(gguf, g + tensor, geom)
        ssm_a = geom.untile(gguf.read_direct(g + "ssm_a"), 1).astype(np.float64)
        if not np.all(ssm_a < 0):
            raise ValueError(f"{g}ssm_a must be strictly negative (-exp(A_log))")
        direct[n + "a_log"] = _direct(np.log(-ssm_a).astype(np.float32), torch.float32, g + "ssm_a")
        direct[n + "dt_bias"] = _direct(
            geom.untile(gguf.read_direct(g + "ssm_dt.bias"), 1), torch.float32, g + "ssm_dt.bias"
        )
        taps = gguf.read_direct(g + "ssm_conv1d.weight")
        channels = np.concatenate(
            [taps[: 2 * geom.key_dim], geom.untile(taps[2 * geom.key_dim :], geom.head_dim)]
        )
        direct[n + "convolution"] = _direct(channels.T, torch.bfloat16, g + "ssm_conv1d.weight")
        direct[n + "norm"] = _norm(gguf, g + "ssm_norm.weight", False)

    if mtp:
        g, p = f"blk.{geom.layers}.", "mtp/layers/0/"
        e, d = _layer(gguf, g, p, geom)
        encoded |= e
        direct |= d
        e, d = _attention(gguf, g, p + "attention/", geom)
        encoded |= e
        direct |= d
        encoded["mtp/input_projection"] = gb.block_source(
            gguf, g + "nextn.eh_proj.weight", (geom.hidden, 2 * geom.hidden), rows()
        )
        for role, tensor in (
            ("embedding_norm", "nextn.enorm.weight"),
            ("hidden_norm", "nextn.hnorm.weight"),
            ("final_norm", "nextn.shared_head_norm.weight"),
        ):
            direct["mtp/" + role] = _norm(gguf, g + tensor, True)

    formats: dict[str, str] = {}
    for name, source in encoded.items():
        fmt = source.read_encoded(0, 1).format
        formats[name] = fmt
        recipe.assign(
            name, format=fmt, method=import_encoded, source=source, activation_policy="AllowA8"
        )
    for name, source in direct.items():
        recipe.assign(
            name, format=model.parameters[name].direct_format, method=cast_direct, source=source
        )
    if geom.tied:
        recipe.share("text/output_head", "text/token_embedding")

    prefixes = [f"text/layers/{layer}/" for layer in range(geom.layers)]
    if mtp:
        prefixes.append("mtp/layers/0/")
    for p in prefixes:
        if p.startswith("text/") and not geom.full_attention(int(p.split("/")[2])):
            n = p + "gdn/"
            qkv = [n + "query", n + "key", n + "value"]
            recipe.group(qkv + [n + "z"] if formats[n + "z"] == formats[n + "query"] else qkv)
            recipe.separate([n + "a_projection", n + "b_projection"])
        else:
            a = p + "attention/"
            gb._group_same_format(recipe, [a + "query", a + "key", a + "gate", a + "value"], formats)
        gb._group_same_format(recipe, [p + "mlp/gate", p + "mlp/up"], formats)


def register() -> None:
    """Expose `qwen3_5_dense_gguf` alongside upstream recipes."""
    gb.RECIPES["qwen3_5_dense_gguf"] = qwen3_5_dense_gguf
