#!/usr/bin/env python3
"""Build GGUF files and reference logits for the inference crate's tests.

The reference is Hugging Face `transformers` running in float32. The GGUF file
is produced by llama.cpp's own converter (`convert_hf_to_gguf.py --outtype bf16`),
so the tests also check that we read real converter output correctly.

Setup is in CONTRIBUTING.md ("Python scripts"): a venv from
scripts/requirements.txt and a llama.cpp checkout at the pinned commit.

Usage:

    # Tiny random Qwen3 and LFM3 models, committed as the CI fixtures.
    reference_logits.py --llama-cpp PATH tiny crates/inference/tests/fixtures

    # A real model, e.g. from `hf download Qwen/Qwen3-0.6B`. Not committed.
    reference_logits.py --llama-cpp PATH model HF_DIR OUT_DIR

Each run writes a `.gguf` file and a `.ref.bin` file (`qwen3-tiny.*` and
`lfm3-tiny.*`, or `model.*`); `model` mode also copies the model's `tokenizer.json`. The
`.ref.bin` layout, all little-endian: u32 token count N, u32 vocab size V,
N u32 token ids, then N*V f32 logits (row per token).

Both modes also write `<stem>-q8_0.*` and `<stem>-q4_0.*`: the BF16 file with
every 2-D tensor quantised by llama.cpp's gguf-py (the equivalent of
`llama-quantize --pure`; like it, a tensor whose rows are not whole blocks,
such as LFM3's convolution weights, stays F32), and `transformers` logits for the model with those
quantised weights dequantised back to float32. Next to each of those it writes
`<stem>-q8_0.llama.bin` and `<stem>-q4_0.llama.bin`, the same layout, with the
logits llama.cpp's CPU backend computes for the quantised GGUF file. These come
from `llama_logits/llama_logits.cpp`, which the script builds against the
llama.cpp checkout under `build-nerva-llama-logits/` (CMake from
scripts/requirements.txt and a C++17 compiler).
"""

import argparse
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Lfm3Config,
    Lfm3ForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
)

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


# llama.cpp converter class of each tiny model's architecture, as
# `(module, class)`, whose vocabulary writing `convert` switches off.
CONVERTERS = {
    "qwen3": ("conversion.qwen", "Qwen3Model"),
    "lfm3": ("conversion.lfm3", "LFM3Model"),
}


def convert(llama_cpp: Path, hf_dir: Path, out: Path, *, no_vocab: str | None) -> None:
    """Converts `hf_dir` to a BF16 GGUF file. `no_vocab` names the
    architecture of a model without a tokenizer (see `CONVERTERS`)."""
    # A fixed name keeps the output reproducible; by default the converter
    # names the model after its input directory, which for `tiny` is random.
    args = [str(hf_dir), "--outtype", "bf16", "--outfile", str(out), "--model-name", out.stem]
    if not no_vocab:
        subprocess.run([sys.executable, str(llama_cpp / "convert_hf_to_gguf.py"), *args], check=True)
        return
    # The tiny model has no tokenizer, and the converter insists on one. Run it
    # in-process with vocabulary writing switched off; tensors and
    # hyperparameters still go through the converter's real code path.
    module, cls = CONVERTERS[no_vocab]
    code = (
        "import sys; sys.path.insert(0, sys.argv.pop(1));"
        "import convert_hf_to_gguf as c;"
        f"from {module} import {cls};"
        f"{cls}.set_vocab = lambda self: None;"
        "c.main()"
    )
    subprocess.run([sys.executable, "-c", code, str(llama_cpp), *args], check=True)


def gguf_params(gguf, arch: str, n_blocks: int, model: torch.nn.Module) -> dict[str, torch.nn.Parameter]:
    """`model`'s parameters by GGUF tensor name, through gguf-py's own map
    from Hugging Face names. Tied parameters appear under each name."""
    tmap = gguf.get_tensor_name_map(gguf.MODEL_ARCH[arch.upper()], n_blocks)
    params = {}
    for name, p in model.named_parameters(remove_duplicate=False):
        gguf_name = tmap.get_name(name, try_suffixes=(".weight",))
        assert gguf_name is not None, name
        params[gguf_name] = p
    return params


def quantize_gguf(llama_cpp: Path, src: Path, dst: Path, qtype_name: str, model: torch.nn.Module) -> None:
    """Writes `src` to `dst` with every 2-D tensor quantised to `qtype_name`;
    1-D tensors (norms), 2-D tensors whose rows are not whole blocks, and all
    metadata are copied, as F32. Each quantised parameter of `model` is
    overwritten with its quantised tensor dequantised to float32.

    Tensors are written one at a time, in row chunks, and go straight into
    `model`: holding every quantised tensor, or a second copy of the model,
    does not fit in memory for Qwen3-4B. Q8_0 and Q4_0 blocks lie within a
    row, so chunking by rows gives the same bytes."""
    sys.path.insert(0, str(llama_cpp / "gguf-py"))
    import gguf

    qtype = gguf.GGMLQuantizationType[qtype_name]
    file_type = gguf.LlamaFileType[f"MOSTLY_{qtype_name}"]
    block, type_size = gguf.GGML_QUANT_SIZES[qtype]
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

    # GGUF lists dims innermost first; numpy and torch want `[rows, cols]`.
    shapes = [tuple(int(d) for d in reversed(t.shape)) for t in reader.tensors]
    quantised = [len(shape) == 2 and shape[1] % block == 0 for shape in shapes]
    for t, shape, q in zip(reader.tensors, shapes, quantised):
        if q:
            nbytes = shape[0] * (shape[1] // block) * type_size
            writer.add_tensor_info(t.name, shape, np.dtype(np.float32), nbytes, raw_dtype=qtype)
        else:
            writer.add_tensor_info(t.name, shape, np.dtype(np.float32), int(np.prod(shape)) * 4)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()

    # With tied embeddings, `lm_head.weight` and `model.embed_tokens.weight`
    # are one parameter under two names, and the GGUF file may have a tensor
    # for each. Keep both names, and copy into the shared data in place.
    n_blocks = int(reader.fields[f"{arch}.block_count"].contents())
    params = gguf_params(gguf, arch, n_blocks, model)
    replaced = set()
    for t, shape, q in zip(reader.tensors, shapes, quantised):
        if not q:
            writer.write_tensor_data(gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float32))
            continue
        p = params[t.name]
        assert tuple(p.shape) == shape, t.name
        chunks = []
        for r in range(0, shape[0], 2048):
            q = gguf.quants.quantize(gguf.quants.dequantize(t.data[r : r + 2048], t.tensor_type), qtype)
            chunks.append(q)
            w = gguf.quants.dequantize(q, qtype).astype(np.float32)
            with torch.no_grad():
                p.data[r : r + 2048].copy_(torch.from_numpy(w))
        writer.write_tensor_data(np.concatenate(chunks))
        replaced.add(p.data_ptr())
    writer.close()
    # Every 2-D parameter must have been replaced. (LFM3's convolution
    # weight, kept as F32, is 3-D in `transformers`.)
    missing = [n for n, p in params.items() if p.ndim == 2 and p.data_ptr() not in replaced]
    assert not missing, missing


def build_llama_logits(llama_cpp: Path) -> Path:
    """Builds `llama_logits` against `llama_cpp` and returns its path."""
    src = Path(__file__).resolve().parent / "llama_logits"
    build = llama_cpp / "build-nerva-llama-logits"
    cmake = [sys.executable, "-m", "cmake"]
    subprocess.run(
        [*cmake, "-S", str(src), "-B", str(build), f"-DLLAMA_CPP={llama_cpp.resolve()}",
         "-DCMAKE_BUILD_TYPE=Release"],
        check=True,
    )
    subprocess.run([*cmake, "--build", str(build), "--config", "Release", "--parallel"], check=True)
    # Multi-config generators (Visual Studio) put the binary in a subdirectory.
    for exe in [build / "llama_logits", build / "Release" / "llama_logits.exe", build / "llama_logits.exe"]:
        if exe.exists():
            return exe
    raise FileNotFoundError(f"llama_logits not found under {build}")


def write_quantised(llama_cpp: Path, gguf: Path, model: torch.nn.Module, tokens: list[int]) -> None:
    """Writes the Q8_0 and Q4_0 copies of `gguf` next to it, with their
    `transformers` and llama.cpp references. Overwrites `model`'s 2-D
    parameters."""
    llama_logits = build_llama_logits(llama_cpp)
    for qtype in ["Q8_0", "Q4_0"]:
        out = gguf.with_name(f"{gguf.stem}-{qtype.lower()}")
        quantize_gguf(llama_cpp, gguf, out.with_suffix(".gguf"), qtype, model)
        write_ref(out.with_suffix(".ref.bin"), tokens, reference(model, tokens))
        # Takes its token ids from the `.ref.bin` just written.
        subprocess.run(
            [str(llama_logits), str(out.with_suffix(".gguf")), str(out.with_suffix(".ref.bin")),
             str(out.with_suffix(".llama.bin"))],
            check=True,
        )


def randomise(model: torch.nn.Module) -> None:
    """The default init gives near-zero activations and all-ones norms, which
    would hide bugs. Use larger weights and non-trivial norm scales."""
    for p in model.parameters():
        if p.ndim == 1:
            p.data = 1.0 + 0.2 * torch.randn_like(p)
        else:
            p.data = torch.randn_like(p) / p[0].numel() ** 0.5
        # Round to bf16 so the bf16 GGUF holds exactly the weights we evaluate.
        # Only parameters: `model.to(bfloat16)` would also round the RoPE
        # frequency buffer and make the reference itself inaccurate.
        p.data = p.data.to(torch.bfloat16).float()


def tiny_model(llama_cpp: Path, out_dir: Path, arch: str, model: torch.nn.Module) -> None:
    stem = f"{arch}-tiny"
    with tempfile.TemporaryDirectory() as tmp:
        model.save_pretrained(tmp)
        convert(llama_cpp, Path(tmp), out_dir / f"{stem}.gguf", no_vocab=arch)
    write_ref(out_dir / f"{stem}.ref.bin", TINY_TOKENS, reference(model, TINY_TOKENS))
    write_quantised(llama_cpp, out_dir / f"{stem}.gguf", model, TINY_TOKENS)


def tiny(llama_cpp: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(0)
    qwen3 = Qwen3ForCausalLM(Qwen3Config(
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
    ))
    randomise(qwen3)
    tiny_model(llama_cpp, out_dir, "qwen3", qwen3)

    # Every layer kind, a window shorter than TINY_TOKENS so that it bounds
    # what attention reads, and LFM3-1.7B's RoPE, kernel and tied head.
    torch.manual_seed(0)
    lfm3 = Lfm3ForCausalLM(Lfm3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        layer_types=["conv", "full_attention", "conv", "sliding_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        sliding_window=4,
        conv_L_cache=7,
        max_position_embeddings=128,
        norm_eps=1e-5,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=True,
        attn_implementation="eager",
    ))
    randomise(lfm3)
    tiny_model(llama_cpp, out_dir, "lfm3", lfm3)


def real(llama_cpp: Path, hf_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    convert(llama_cpp, hf_dir, out_dir / "model.gguf", no_vocab=None)
    # The engine tokenises with the original tokenizer.json, not GGUF metadata.
    # Copy the bytes only: files in the Hugging Face cache are read-only, and
    # copying their mode as well would make the next run fail to overwrite
    # this one.
    dst = out_dir / "tokenizer.json"
    dst.unlink(missing_ok=True)
    shutil.copyfile(hf_dir / "tokenizer.json", dst)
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
