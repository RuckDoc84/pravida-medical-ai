"""Offline CPU-only LingSante chat-template parity."""

import hashlib
import os
import tempfile
from pathlib import Path

FILES = {
    "chat_template.jinja": (5984, "e09aa078bed51073b54103ff6476f47f3b68783e593aaf6e36a61bf0d1f5b90a"),
    "config.json": (3219, "e3aed59440c7245ed8a8eb320fc95d6859d892f26925b25d1fecc7370e4ee835"),
    "special_tokens_map.json": (580, "69b63b9f81044ead642d16a5fdc01bcc737dc1183746485c8397ab14d3126614"),
    "tokenizer.json": (12205732, "40fb9d7d7795b8bd305aeff39ce9963f3f450915b9553f2938e009be9a1fed60"),
    "tokenizer_config.json": (49701, "616f1e4ef8474790ea3ac6781a9de2df33f89e0c94a62cefaff7db1808326db1"),
}


class CpuTokenizer:
    def __init__(self, directory):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        from transformers import AutoTokenizer

        with tempfile.TemporaryDirectory(prefix="pravida-tokenizer-") as scratch:
            vetted = Path(scratch)
            for filename, (length, digest) in FILES.items():
                with (directory / filename).open("rb") as handle:
                    content = handle.read(length + 1)
                if len(content) != length or hashlib.sha256(content).hexdigest() != digest:
                    raise ValueError("Unexpected frozen tokenizer artifact: " + filename)
                (vetted / filename).write_bytes(content)
            # The local staged directory contains only exact, SHA-256-vetted files; Hub is disabled.
            self.tokenizer = AutoTokenizer.from_pretrained(  # nosec B615
                vetted, local_files_only=True, trust_remote_code=False
            )
        if self.tokenizer.eos_token_id != 156895:
            raise ValueError("Unexpected EOS token")

    def ids(self, messages, thinking):
        value = self.tokenizer.apply_chat_template(
            messages, tools=None, tokenize=True, add_generation_prompt=True, enable_thinking=thinking
        )
        if hasattr(value, "keys"):
            value = value["input_ids"]
        if hasattr(value, "tolist"):
            value = value.tolist()
        if isinstance(value, list) and len(value) == 1 and isinstance(value[0], list):
            value = value[0]
        if not isinstance(value, list) or not all(type(n) is int for n in value):
            raise ValueError("Unexpected tokenizer result")
        return value

    def __call__(self, messages, thinking):
        return len(self.ids(messages, thinking))
