#!/usr/bin/env python3
"""Render chat-template fixtures for the inference crate's tests.

`ChatTemplate::render` must produce the prompt `transformers` produces with
`apply_chat_template`, byte for byte, including conversations with tools,
tool calls and tool results. This script renders a fixed set of
conversations with each model's own template and writes, for each model:

    OUT_DIR/<model>/template.jinja        the model's chat template
    OUT_DIR/<model>/special_tokens.json   {"bos": ..., "eos": ...} as the template sees them
    OUT_DIR/<model>/<case>.txt            the rendered prompt of each case

and once:

    OUT_DIR/cases.json                    the conversations, in Nerva's IR shape

The cases are written in the IR's shape (`tools` as name/description/
parameters, `tool_calls` as id/name/arguments) and converted here to the
shape Hugging Face templates take, the same way `ChatTemplate::render` does.
The Rust test reads `cases.json`, builds IR requests from it and compares.

Setup is in CONTRIBUTING.md ("Python scripts"). Needs network access to
download the tokenizers from the Hugging Face Hub, at pinned revisions.

Usage:

    chat_template_fixtures.py crates/inference/tests/fixtures/chat_templates
"""

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer

MODELS = {
    "qwen3": ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"),
    "lfm3": ("LiquidAI/LFM3-1.7B", "f72dfe953f534820b0cbbbff63b003fd2d43ced5"),
}

RUN_COMMAND = {
    "name": "run_command",
    # `<`, `&`, `'` and non-ASCII text check that `tojson` matches Python's
    # `json.dumps`, which escapes none of them.
    "description": "Run a shell command & return its output (stdout < 64 KiB). Don't use 'sudo'. Ünïcode.",
    "parameters": {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "The command line."},
            "timeout": {"type": "integer"},
        },
        "required": ["command"],
    },
}

READ_FILE = {
    "name": "read_file",
    "description": "Read a text file.",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "offset": {"type": "integer"},
            "numbered": {"type": "boolean"},
            "ranges": {"type": "array", "items": {"type": "integer"}},
        },
        "required": ["path"],
    },
}


def text(role, content):
    return {"role": role, "content": content}


def call(id, name, arguments):
    return {"id": id, "name": name, "arguments": arguments}


def assistant(content, *calls):
    return {"role": "assistant", "content": content, "tool_calls": list(calls)}


def result(call_id, content):
    return {"role": "tool", "content": content, "tool_call_id": call_id}


CASES = {
    # Without tools the prompt must be what it was before tools existed.
    "no_tools": {
        "tools": [],
        "messages": [
            text("system", "Be brief."),
            text("user", "Hi"),
            text("assistant", "Hello."),
            text("user", "Bye"),
        ],
    },
    "tools_first_turn": {
        "tools": [RUN_COMMAND, READ_FILE],
        "messages": [
            text("system", "You are a coding agent."),
            text("user", "How many lines does README.md have?"),
        ],
    },
    "tools_without_system": {
        "tools": [READ_FILE],
        "messages": [text("user", "Show me main.rs")],
    },
    "call_and_result": {
        "tools": [RUN_COMMAND],
        "messages": [
            text("user", "How many lines does README.md have?"),
            assistant("", call("call_0", "run_command", {"command": "wc -l README.md"})),
            result("call_0", "120 README.md"),
        ],
    },
    "text_and_two_calls": {
        "tools": [RUN_COMMAND, READ_FILE],
        "messages": [
            text("system", "You are a coding agent."),
            text("user", "Compare the two files."),
            assistant(
                "Let me read both.",
                call(
                    "call_1",
                    "read_file",
                    {"path": "a.txt", "offset": 3, "numbered": True, "ranges": [1, 2]},
                ),
                call("call_2", "read_file", {"path": "b.txt"}),
            ),
            result("call_1", "alpha"),
            result("call_2", "beta"),
        ],
    },
    "multi_step": {
        "tools": [RUN_COMMAND],
        "messages": [
            text("user", "What is in this directory?"),
            assistant("", call("call_3", "run_command", {"command": "ls", "timeout": 5})),
            result("call_3", "Cargo.toml\nsrc"),
            text("assistant", "A Rust crate: Cargo.toml and src."),
            text("user", "Thanks"),
        ],
    },
}


def hf_tools(tools):
    """IR tools as `transformers` takes them: OpenAI function tools."""
    return [{"type": "function", "function": t} for t in tools]


def hf_message(m):
    """An IR message as Hugging Face templates take it.

    `tool_calls` and `tool_call_id` are present only when set, and call
    arguments are a mapping (LFM3's template refuses a JSON string).
    """
    out = {"role": m["role"], "content": m["content"]}
    if m.get("tool_calls"):
        out["tool_calls"] = [
            {
                "id": c["id"],
                "type": "function",
                "function": {"name": c["name"], "arguments": c["arguments"]},
            }
            for c in m["tool_calls"]
        ]
    if m.get("tool_call_id") is not None:
        out["tool_call_id"] = m["tool_call_id"]
    return out


def write(path, content):
    # Bytes as rendered: no newline translation on Windows.
    path.write_text(content, encoding="utf-8", newline="")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write(args.out_dir / "cases.json", json.dumps(CASES, indent=2, ensure_ascii=False) + "\n")

    for model, (repo, revision) in MODELS.items():
        tok = AutoTokenizer.from_pretrained(repo, revision=revision)
        out = args.out_dir / model
        out.mkdir(exist_ok=True)
        write(out / "template.jinja", tok.chat_template)
        special = {"bos": tok.bos_token or "", "eos": tok.eos_token or ""}
        write(out / "special_tokens.json", json.dumps(special) + "\n")
        for name, case in CASES.items():
            prompt = tok.apply_chat_template(
                [hf_message(m) for m in case["messages"]],
                tools=hf_tools(case["tools"]) or None,
                add_generation_prompt=True,
                enable_thinking=False,
                tokenize=False,
            )
            write(out / f"{name}.txt", prompt)
        print(f"{model}: {len(CASES)} cases from {repo}@{revision[:12]}")


if __name__ == "__main__":
    main()
