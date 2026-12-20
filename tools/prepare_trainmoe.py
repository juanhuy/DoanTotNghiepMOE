#!/usr/bin/env python3
"""Standalone TrainModelMoe (.pt) -> merged row-wise INT8 Safetensors converter.

Uses Python standard library only (reads PyTorch ZIP checkpoints directly and
writes Safetensors shards compatible with MoE-TierEngine with `qk_norm: false`).
Creates a new output directory; never overwrites existing output.
"""
import argparse
import array
import io
import json
import math
import os
from pathlib import Path
import pickle
import shutil
import struct
import sys
import zipfile


class _FakeTensor:
    def __init__(self, storage, offset, size, stride):
        self.storage = storage
        self.offset = offset
        self.size = tuple(size)
        self.stride = tuple(stride)


class _TorchUnpickler(pickle.Unpickler):
    def find_class(self, mod, name):
        if mod == "torch._utils" and name == "_rebuild_tensor_v2":
            return lambda storage, offset, size, stride, *args: _FakeTensor(
                storage, offset, size, stride
            )
        if mod.startswith("torch"):
            return f"{mod}.{name}"
        return super().find_class(mod, name)

    def persistent_load(self, pid):
        return pid


def _is_row_major_contiguous(size, stride):
    expected = 1
    for dim, st in zip(reversed(size), reversed(stride)):
        if dim != 1 and st != expected:
            return False
        expected *= dim
    return True


def _write_safetensors(tensors, target: Path):
    """Write {name: (dtype_str, shape_list, bytes_or_bytearray)} to Safetensors."""
    header = {}
    offset = 0
    ordered = []
    for name in sorted(tensors):
        dtype, shape, payload = tensors[name]
        end = offset + len(payload)
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, end],
        }
        ordered.append(payload)
        offset = end
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    temp = target.with_suffix(".tmp")
    with open(temp, "wb") as handle:
        handle.write(struct.pack("<Q", len(header_bytes)))
        handle.write(header_bytes)
        for payload in ordered:
            handle.write(payload)
    os.replace(temp, target)


def _quantize_matrix_int8_rowwise(raw_f32: bytes, rows: int, cols: int):
    vals = array.array("f")
    vals.frombytes(raw_f32)
    if sys.byteorder != "little":
        vals.byteswap()
    if len(vals) != rows * cols:
        raise ValueError(f"expected {rows * cols} floats, got {len(vals)}")

    q_out = bytearray(rows * cols)
    scales = array.array("f", [0.0]) * rows
    for r in range(rows):
        base = r * cols
        row = vals[base : base + cols]
        amax = 0.0
        for v in row:
            if not math.isfinite(v):
                raise ValueError("non-finite weight in expert tensor")
            av = abs(v)
            if av > amax:
                amax = av
        scale = max(amax, 1e-12) / 127.0
        scales[r] = scale
        inv = 1.0 / scale
        for c in range(cols):
            q = round(row[c] * inv)
            if q > 127:
                q = 127
            elif q < -128:
                q = -128
            q_out[base + c] = q & 0xFF
    if sys.byteorder != "little":
        scales.byteswap()
    return bytes(q_out), scales.tobytes()


def convert(checkpoint_path: Path, output: Path, tokenizer_json: Path | None = None):
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")

    with zipfile.ZipFile(checkpoint_path, "r") as zf:
        pkl_entries = [n for n in zf.namelist() if n.endswith("/data.pkl")]
        if len(pkl_entries) != 1:
            raise ValueError(f"expected single data.pkl in {checkpoint_path}")
        archive_prefix = pkl_entries[0][: -len("data.pkl")]
        ckpt = _TorchUnpickler(io.BytesIO(zf.read(pkl_entries[0]))).load()
        if "model_state" not in ckpt or "config" not in ckpt:
            raise ValueError("checkpoint must contain 'model_state' and 'config'")

        model_cfg = ckpt["config"]["model"]
        if model_cfg.get("ffn_type", "moe") != "moe":
            raise ValueError("only MoE checkpoints are supported")
        d = int(model_cfg["d_model"])
        expert_width = int(model_cfg["expert_hidden_dim"])
        n_layers = int(model_cfg["n_layers"])
        n_heads = int(model_cfg["n_heads"])
        n_kv_heads = int(model_cfg["n_kv_heads"])
        num_experts = int(model_cfg["num_experts"])
        top_k = int(model_cfg["top_k"])
        vocab_size = int(model_cfg["vocab_size"])
        max_seq_len = int(model_cfg["max_seq_len"])
        head_dim = d // n_heads

        ms = ckpt["model_state"]

        def read_f32_bytes(name: str, expected_shape: tuple[int, ...]) -> bytes:
            if name not in ms:
                raise ValueError(f"missing tensor in checkpoint: {name}")
            t = ms[name]
            if t.size != expected_shape:
                raise ValueError(f"{name}: expected shape {expected_shape}, got {t.size}")
            if not _is_row_major_contiguous(t.size, t.stride):
                raise ValueError(f"{name}: non-contiguous tensor is not supported")
            storage_tag, storage_type, storage_key = t.storage[0], t.storage[1], t.storage[2]
            if storage_tag != "storage" or storage_type != "torch.FloatStorage":
                raise ValueError(f"{name}: unsupported storage {storage_type} (expected FloatStorage)")
            raw = zf.read(f"{archive_prefix}data/{storage_key}")
            numel = 1
            for dim in expected_shape:
                numel *= dim
            start = t.offset * 4
            end = start + numel * 4
            if end > len(raw):
                raise ValueError(f"{name}: storage truncated ({len(raw)} < {end})")
            return raw[start:end]

        output.mkdir(parents=True, exist_ok=False)
        (output / "INCOMPLETE").write_text(
            "Conversion in progress; do not run this directory.\n", encoding="utf-8"
        )

        buffer = {}
        buf_bytes = 0
        shard_id = 0

        def flush():
            nonlocal buffer, buf_bytes, shard_id
            if not buffer:
                return
            _write_safetensors(buffer, output / f"model-{shard_id:05d}.safetensors")
            buffer, buf_bytes = {}, 0
            shard_id += 1

        def add(group):
            nonlocal buf_bytes
            group_size = sum(len(payload) for _, _, payload in group.values())
            if buf_bytes > 0 and buf_bytes + group_size > 64 * 1024 * 1024:
                flush()
            buffer.update(group)
            buf_bytes += group_size
            if buf_bytes >= 64 * 1024 * 1024:
                flush()

        # 1. Dense weights (kept in F32; untie lm_head from tok_emb for engine loader)
        tok_bytes = read_f32_bytes("tok_emb.weight", (vocab_size, d))
        add({"model.embed_tokens.weight": ("F32", [vocab_size, d], tok_bytes)})
        lm_bytes = (
            read_f32_bytes("lm_head.weight", (vocab_size, d))
            if "lm_head.weight" in ms
            else tok_bytes
        )
        add({"lm_head.weight": ("F32", [vocab_size, d], lm_bytes)})
        add({"model.norm.weight": ("F32", [d], read_f32_bytes("norm.weight", (d,)))})

        qd = n_heads * head_dim
        kd = n_kv_heads * head_dim
        for layer in range(n_layers):
            src_p = f"layers.{layer}"
            dst_p = f"model.layers.{layer}"
            add(
                {
                    f"{dst_p}.input_layernorm.weight": (
                        "F32",
                        [d],
                        read_f32_bytes(f"{src_p}.attn_norm.weight", (d,)),
                    ),
                    f"{dst_p}.post_attention_layernorm.weight": (
                        "F32",
                        [d],
                        read_f32_bytes(f"{src_p}.ffn_norm.weight", (d,)),
                    ),
                    f"{dst_p}.self_attn.q_proj.weight": (
                        "F32",
                        [qd, d],
                        read_f32_bytes(f"{src_p}.attn.q_proj.weight", (qd, d)),
                    ),
                    f"{dst_p}.self_attn.k_proj.weight": (
                        "F32",
                        [kd, d],
                        read_f32_bytes(f"{src_p}.attn.k_proj.weight", (kd, d)),
                    ),
                    f"{dst_p}.self_attn.v_proj.weight": (
                        "F32",
                        [kd, d],
                        read_f32_bytes(f"{src_p}.attn.v_proj.weight", (kd, d)),
                    ),
                    f"{dst_p}.self_attn.o_proj.weight": (
                        "F32",
                        [d, qd],
                        read_f32_bytes(f"{src_p}.attn.o_proj.weight", (d, qd)),
                    ),
                    f"{dst_p}.mlp.gate.weight": (
                        "F32",
                        [num_experts, d],
                        read_f32_bytes(f"{src_p}.moe.router.weight", (num_experts, d)),
                    ),
                }
            )
        flush()

        # 2. Expert weights -> merged per-row INT8 + FP32 scales
        for layer in range(n_layers):
            for expert in range(num_experts):
                src_e = f"layers.{layer}.moe.experts.{expert}"
                dst_e = f"model.layers.{layer}.mlp.experts.{expert}"
                merged_w = bytearray()
                merged_s = bytearray()
                for proj, shape in [
                    ("w_gate", (expert_width, d)),
                    ("w_up", (expert_width, d)),
                    ("w_down", (d, expert_width)),
                ]:
                    raw = read_f32_bytes(f"{src_e}.{proj}.weight", shape)
                    qw, qs = _quantize_matrix_int8_rowwise(raw, shape[0], shape[1])
                    merged_w.extend(qw)
                    merged_s.extend(qs)
                add(
                    {
                        f"{dst_e}.merged_weight": ("I8", [len(merged_w)], bytes(merged_w)),
                        f"{dst_e}.qs": ("F32", [2 * expert_width + d], bytes(merged_s)),
                    }
                )
            print(f"Converted layer {layer + 1}/{n_layers}", flush=True)
        flush()

        hf_config = {
            "model_type": "qwen3_moe",
            "hidden_size": d,
            "intermediate_size": expert_width,
            "moe_intermediate_size": expert_width,
            "num_hidden_layers": n_layers,
            "num_attention_heads": n_heads,
            "num_key_value_heads": n_kv_heads,
            "head_dim": head_dim,
            "num_experts": num_experts,
            "num_experts_per_tok": top_k,
            "vocab_size": vocab_size,
            "max_position_embeddings": max_seq_len,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "norm_topk_prob": True,
            "qk_norm": False,
            "eos_token_id": vocab_size - 1,
            "hidden_act": "silu",
            "decoder_sparse_step": 1,
            "mlp_only_layers": [],
            "tie_word_embeddings": False,
        }
        (output / "config.json").write_text(
            json.dumps(hf_config, indent=2) + "\n", encoding="utf-8"
        )
        # Base LM passthrough template so web UI / chat endpoint can run raw prompts.
        tok_cfg = {
            "bos_token": "<|endoftext|>",
            "eos_token": "<|endoftext|>",
            "chat_template": "{% for message in messages %}{{ message['content'] }}{% endfor %}",
        }
        (output / "tokenizer_config.json").write_text(
            json.dumps(tok_cfg, indent=2) + "\n", encoding="utf-8"
        )
        if tokenizer_json is not None:
            shutil.copy2(tokenizer_json, output / "tokenizer.json")

        (output / "INCOMPLETE").unlink()
        print(f"Done: wrote INT8 Safetensors checkpoint to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to TrainModelMoe .pt checkpoint (e.g. references/TrainModelMoe/best.pt)",
    )
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument(
        "--tokenizer-json",
        type=Path,
        default=None,
        help="Optional HF GPT-2 tokenizer.json to copy into output directory",
    )
    args = parser.parse_args()
    convert(args.checkpoint, args.out, args.tokenizer_json)


if __name__ == "__main__":
    main()
