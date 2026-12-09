"""Tests for the Qwen4-native tokenizer entry (LP-0MXFC28I70071WZQ).

The preset swap to `Qwen4-35B-A3B` at `UD-Q8_K_XL` binds routing/persistence
token counting to a new vendored tokenizer (`tokenizer: qwen`, renamed from
`qwen4` by LP-0MXFC2AGX003PAQV). Qwen4 reuses
the Qwen3.5 BPE vocabulary — the same 248,044 entries and 247,587 merges as the
Qwen3.6 file — but its `tokenizer-compat/tokenizer.json` drops the NFC
normalizer and marks the tool/thinking tokens `special: true`.

Counting is only useful if it matches the server's own tokenizer, so the
expected counts below are the ones the Qwen4 `llama-server` returned from
`/tokenize` (`add_special: false`) on this exact corpus, recorded in
`docs/dev/qwen4-chat-preset-swap-LP-0MXFC28I70071WZQ.md`. The decomposed-Unicode
case is the discriminating one: the Qwen3.6 file's NFC normalizer collapses it
and under-counts by one token, which is why the preset is not simply pointed at
the existing `qwen3` entry.
"""

from pathlib import Path

import pytest
import yaml
from proxy.tokenizers import TOKENIZER_REGISTRY, get_tokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "proxy" / "config.yaml"
VENDORED = REPO_ROOT / "proxy" / "proxy" / "tokenizer_data" / "qwen" / "tokenizer.json"

#: Server-measured counts (/tokenize, add_special=false) on the parity corpus.
SERVER_COUNTS = {
    "prose": ("The quick brown fox jumps over the lazy dog. "
              "Pack my box with five dozen liquor jugs.", 20),
    "code": ("def add(a: int, b: int) -> int:\n    return a + b\n", 20),
    "unicode": ("Café naïve — Zürich; combining: e\u0301 vs é; emoji 🙂", 17),
    "path": ("/home/rgardler/.cache/huggingface/hub/"
             "models--unsloth--Qwen4-35B-A3B-GGUF/snapshots", 33),
    "numbers": (" ".join(str(i) for i in range(50)), 139),
}


def _qwen_tokenizer():
    tok = get_tokenizer("qwen")
    assert tok is not None, "vendored qwen tokenizer must load"
    return tok


class TestRegistry:
    def test_qwen_entry_registered(self):
        assert "qwen" in TOKENIZER_REGISTRY

    def test_vendored_file_committed(self):
        assert VENDORED.is_file(), f"missing vendored tokenizer: {VENDORED}"

    def test_qwen3_entry_retained_for_rollback(self):
        """The Qwen3.6 entry stays registered so a preset rollback still counts."""
        assert "qwen3" in TOKENIZER_REGISTRY
        assert get_tokenizer("qwen3") is not None


class TestServerParity:
    @pytest.mark.parametrize("case", sorted(SERVER_COUNTS))
    def test_count_matches_server_tokenizer(self, case):
        text, expected = SERVER_COUNTS[case]
        actual = len(_qwen_tokenizer().encode(text).ids)
        assert actual == expected, (
            f"{case}: qwen counted {actual}, server counted {expected}"
        )

    def test_unicode_case_discriminates_from_qwen3_file(self):
        """The old entry under-counts NFC-sensitive text — the whole reason the
        swap vendors a separate file instead of reusing `qwen3`."""
        text, expected = SERVER_COUNTS["unicode"]
        qwen3 = get_tokenizer("qwen3")
        assert qwen3 is not None
        assert len(qwen3.encode(text).ids) == expected - 1
        assert len(_qwen_tokenizer().encode(text).ids) == expected

    def test_vocabulary_matches_qwen4_vocabulary_size(self):
        """248,044 base entries + 33 added special tokens."""
        assert len(_qwen_tokenizer().get_vocab()) == 248077


class TestConfigBinding:
    def test_local_models_bind_qwen_tokenizer(self):
        cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
        bound = {
            name: model.get("tokenizer")
            for name, model in cfg["models"].items()
            if isinstance(model, dict) and model.get("tokenizer")
        }
        assert bound, "expected at least one model to bind a tokenizer"
        assert set(bound.values()) == {"qwen"}, bound
        assert set(bound) == {"private", "plan", "author", "code"}, bound
