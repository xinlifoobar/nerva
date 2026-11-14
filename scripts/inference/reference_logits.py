#!/usr/bin/env python3
"""Build GGUF files and reference logits for the inference crate's tests.

The reference is Hugging Face `transformers` running in float32. The GGUF file
is produced by llama.cpp's own converter (`convert_hf_to_gguf.py --outtype bf16`),
so the tests also check that we read real converter output correctly.

Setup is in CONTRIBUTING.md ("Python scripts"): a venv from
scripts/requirements.txt and a llama.cpp checkout at the pinned commit.

Usage:

    # Tiny random model, committed as the CI fixture.
    reference_logits.py --llama-cpp PATH tiny crates/inference/tests/fixtures

    # A real model, e.g. from `hf download Qwen/Qwen3-0.6B`. Not committed.
    reference_logits.py --llama-cpp PATH model HF_DIR OUT_DIR

Each run writes a `.gguf` file and a `.ref.bin` file (`qwen3-tiny.*` or
`model.*`); `model` mode also copies the model's `tokenizer.json`. The
`.ref.bin` layout, all little-endian: u32 token count N, u32 vocab size V,
N u32 token ids, then N*V f32 logits (row per token).

Both modes also write `<stem>-q8_0.*` and `<stem>-q4_0.*`: the BF16 file with
every 2-D tensor quantised by llama.cpp's gguf-py (the equivalent of
`llama-quantize --pure`), and `transformers` logits for the model with those
quantised weights dequantised back to float32.
"""

import argparse
import copy
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

TINY_TOKENS = [1, 17, 42, 255, 3, 128, 7, 99, 200, 64]
PROMPT = "The capital of France is Paris. The capital of Germany is"


def write_ref(path: Path, tokens: list[int], logits: torch.Tensor) -> None:
    n, vocab = logits.shape
    assert n == len(tokens)
    with path.open("wb") as f:
        f.write(struct.pack("<II", n, vocab))
        f.write(struct.pack(f"<{n}I", *tokens))
        f.write(logits.to(torch.float32).contiguous().numpy().astype("<f4").tobytes())


@torch.no_grad()
def reference(model: torch.nn.Module, tokens: list[int]) -> torch.Tensor:
    model.eval()
    return model(torch.tensor([tokens])).logits[0].float()


def convert(llama_cpp: Path, hf_dir: Path, out: Path, *, no_vocab: bool) -> None:
    # A fixed name keeps the output reproducible; by default the converter
    # names the model after its input directory, which for `tiny` is random.
    args = [str(hf_dir), "--outtype", "bf16", "--outfile", str(out), "--model-name", out.stem]
    if not no_vocab:
        subprocess.run([sys.executable, str(llama_cpp / "convert_hf_to_gguf.py"), *args], check=True)
        return
    # The tiny model has no tokenizer, and the converter insists on one. Run it
    # in-process with vocabulary writing switched off; tensors and
    # hyperparameters still go through the converter's real code path.
    code = (
        "import sys; sys.path.insert(0, sys.argv.pop(1));"
        "import convert_hf_to_gguf as c;"
        "from conversion.qwen import Qwen3Model;"
        "Qwen3Model.set_vocab = lambda self: None;"
        "c.main()"
    )
    subprocess.run([sys.executable, "-c", code, str(llama_cpp), *args], check=True)


# GGUF tensor name (without `blk.N.` and `.weight`) to Hugging Face Qwen3
# parameter name. Only 2-D tensors: those are the ones quantisation changes.
HF_NAMES = {
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
}


def hf_name(gguf_name: str) -> str:
    base = gguf_name.removesuffix(".weight")
    if base == "token_embd":
        return "model.embed_tokens.weight"
    if base == "output":
        return "lm_head.weight"
    _, layer, kind = base.split(".")
    return f"model.layers.{layer}.{HF_NAMES[kind]}.weight"


def quantize_gguf(llama_cpp: Path, src: Path, dst: Path, qtype_name: str) -> dict[str, np.ndarray]:
    """Writes `src` to `dst` with every 2-D tensor quantised to `qtype_name`;
    1-D tensors (norms) and all metadata are copied. Returns the quantised
    tensors dequantised to float32, by GGUF name, shaped `[rows, cols]`."""
    sys.path.insert(0, str(llama_cpp / "gguf-py"))
    import gguf

    qtype = gguf.GGMLQuantizationType[qtype_name]
    file_type = gguf.LlamaFileType[f"MOSTLY_{qtype_name}"]
    reader = gguf.GGUFReader(src)
    arch = reader.fields[gguf.Keys.General.ARCHITECTURE].contents()
    writer = gguf.GGUFWriter(dst, arch)
    for field in reader.fields.values():
        # Written by GGUFWriter itself.
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        val_type = field.types[0]
        sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
        value = int(file_type) if field.name == gguf.Keys.General.FILE_TYPE else field.contents()
        writer.add_key_value(field.name, value, val_type, sub_type=sub_type)

    dequantized = {}
    for t in reader.tensors:
        weights = gguf.quants.dequantize(t.data, t.tensor_type)
        if weights.ndim == 2:
            q = gguf.quants.quantize(weights, qtype)
            writer.add_tensor(t.name, q, raw_dtype=qtype)
            dequantized[t.name] = gguf.quants.dequantize(q, qtype)
        else:
            assert t.tensor_type == gguf.GGMLQuantizationType.F32, t.name
            writer.add_tensor(t.name, weights)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return dequantized


def with_weights(model: torch.nn.Module, weights: dict[str, np.ndarray]) -> torch.nn.Module:
    """A copy of `model` whose 2-D parameters are replaced by `weights`."""
    model = copy.deepcopy(model)
    # With tied embeddings, `lm_head.weight` and `model.embed_tokens.weight`
    # are one parameter under two names, and the GGUF file has a tensor for
    # each. Keep both names, so that each tensor finds its parameter.
    params = dict(model.named_parameters(remove_duplicate=False))
    for name, w in weights.items():
        p = params.pop(hf_name(name))
        assert tuple(p.shape) == w.shape, name
        p.data = torch.from_numpy(w.astype(np.float32))
    # Every 2-D parameter must have been replaced.
    assert all(p.ndim == 1 for p in params.values()), list(params)
    return model


def write_quantised(llama_cpp: Path, gguf: Path, model: torch.nn.Module, tokens: list[int]) -> None:
    """Writes the Q8_0 and Q4_0 copies of `gguf` next to it, with their references."""
    for qtype in ["Q8_0", "Q4_0"]:
        out = gguf.with_name(f"{gguf.stem}-{qtype.lower()}")
        weights = quantize_gguf(llama_cpp, gguf, out.with_suffix(".gguf"), qtype)
        logits = reference(with_weights(model, weights), tokens)
        write_ref(out.with_suffix(".ref.bin"), tokens, logits)


def tiny(llama_cpp: Path, out_dir: Path) -> None:
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        rope_theta=1_000_000.0,
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
        attn_implementation="eager",
    )
    model = Qwen3ForCausalLM(config)
    # The default init gives near-zero activations and all-ones norms, which
    # would hide bugs. Use larger weights and non-trivial norm scales.
    for p in model.parameters():
        if p.ndim == 1:
            p.data = 1.0 + 0.2 * torch.randn_like(p)
        else:
            p.data = torch.randn_like(p) / p.shape[1] ** 0.5
        # Round to bf16 so the bf16 GGUF holds exactly the weights we evaluate.
        # Only parameters: `model.to(bfloat16)` would also round the RoPE
        # frequency buffer and make the reference itself inaccurate.
        p.data = p.data.to(torch.bfloat16).float()

    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        model.save_pretrained(tmp)
        convert(llama_cpp, Path(tmp), out_dir / "qwen3-tiny.gguf", no_vocab=True)
    write_ref(out_dir / "qwen3-tiny.ref.bin", TINY_TOKENS, reference(model, TINY_TOKENS))

    write_quantised(llama_cpp, out_dir / "qwen3-tiny.gguf", model, TINY_TOKENS)


def real(llama_cpp: Path, hf_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    convert(llama_cpp, hf_dir, out_dir / "model.gguf", no_vocab=False)
    # The engine tokenises with the original tokenizer.json, not GGUF metadata.
    shutil.copy(hf_dir / "tokenizer.json", out_dir / "tokenizer.json")
    tokens = AutoTokenizer.from_pretrained(hf_dir)(PROMPT)["input_ids"]
    model = AutoModelForCausalLM.from_pretrained(
        hf_dir, dtype=torch.float32, attn_implementation="eager"
    )
    write_ref(out_dir / "model.ref.bin", tokens, reference(model, tokens))
    write_quantised(llama_cpp, out_dir / "model.gguf", model, tokens)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--llama-cpp", type=Path, required=True, help="llama.cpp checkout")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tiny")
    t.add_argument("out_dir", type=Path)
    m = sub.add_parser("model")
    m.add_argument("hf_dir", type=Path)
    m.add_argument("out_dir", type=Path)
    a = p.parse_args()
    if a.cmd == "tiny":
        tiny(a.llama_cpp, a.out_dir)
    else:
        real(a.llama_cpp, a.hf_dir, a.out_dir)


if __name__ == "__main__":
    main()
