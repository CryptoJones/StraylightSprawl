"""tools/test_setup_inkling2.py - tests for the Inkling 2 Mini installer path in setup.py.

Uses the same mocked-PC harness as tools/test_setup_golden.py: no downloads, no builds, no GPU.
Asserts the written run config under --yes has 0 questions and the right contents.

    python -m unittest tools.test_setup_inkling2 -v
"""
from __future__ import annotations

import contextlib
import io
import json
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import setup  # noqa: E402


def card(i, name, vram, arch):
    return {"index": i, "name": name, "vram_gb": vram, "arch": arch, "driver": "580.97"}


def normalize(v, t: Path):
    """The config with the temp folder and the platform's names taken out."""
    if isinstance(v, dict):
        return {k: normalize(x, t) for k, x in v.items()}
    if isinstance(v, list):
        return [normalize(x, t) for x in v]
    if isinstance(v, str):
        return re.sub(rf"(?<![\w.-]){re.escape(setup.EXE)}(?![\w.-])", "<EXE>",
                      v.replace(str(t), "<T>").replace("\\", "/"))
    return v


def inkling_install(ram, nvidia, amd, argv, answers=None, extra=()):
    """setup.main() on a mocked PC for inkling2 -> (exit code, printed text, the written config, questions asked).
    answers=None means --yes (a question fails the run)."""
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        (t / "data" / "models" / "inkling2").mkdir(parents=True)
        asked = []

        def fake_input(prompt=""):
            asked.append(prompt)
            if answers is None:
                raise AssertionError(f"asked {prompt!r} with --yes")
            if isinstance(answers, list):
                return answers.pop(0) if answers else ""
            return answers

        def fake_download(url, dst, what=None):
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(b"")
            setup.mark(dst)

        def fake_build_helper(archs):
            so_dir = t / "engine-inkling"
            so_dir.mkdir(exist_ok=True)
            so = so_dir / "libstrata_helper_inkling2_hip.so"
            so.write_bytes(b"")
            return so

        def fake_tokenizer_run(cmd, **kw):
            # simulate the tokenizer extraction
            out_dir = None
            for i, arg in enumerate(cmd):
                if arg == "--out":
                    out_dir = Path(cmd[i + 1])
                    break
            if out_dir:
                tok = out_dir / "tokenizer"
                tok.mkdir(parents=True, exist_ok=True)
                (tok / "vocab.json").write_text("{}")
                (tok / "merges.txt").write_text("")
                (tok / "token_type.json").write_text("[]")
                (tok / "tokenizer.json").write_text("{}")
                (tok / "chat_template.jinja").write_text(
                    "{% generation %}{{ messages }}{% endgeneration %}")

        patches = [
            mock.patch.object(setup, "ROOT", t),
            mock.patch.object(setup, "GPU_PICK", None),
            mock.patch.object(setup, "data_folder", lambda d: (t / "data", [])),
            mock.patch.object(setup, "load_settings", lambda: {}),
            mock.patch.object(setup, "save_settings", lambda s: None),
            mock.patch.object(setup, "gpus", lambda: nvidia),
            mock.patch.object(setup, "amd_gpus", lambda: amd),
            mock.patch.object(setup, "ram_gb", lambda: ram),
            mock.patch.object(setup, "cpu_info", lambda: ("Test CPU", True, False)),
            mock.patch.object(setup, "cpu_cores", lambda: None),
            mock.patch.object(setup, "page_file_gb", lambda: 16.0),
            mock.patch.object(setup, "is_wsl", lambda: False),
            mock.patch.object(setup, "rotational_disk", lambda p: None),
            mock.patch.object(setup, "free_gb", lambda p: 900.0),
            mock.patch.object(setup, "pip_install", lambda *a, **k: None),
            mock.patch.object(setup, "get_llama_cpp", lambda: t / "llama.cpp"),
            mock.patch.object(setup, "get_prebuilt", lambda *a, **k: t / "engine"),
            mock.patch.object(setup, "update_installed_engine", lambda *a, **k: None),
            mock.patch.object(setup, "download", fake_download),
            mock.patch.object(setup, "check_shards", lambda shards: None),
            mock.patch.object(setup, "verify_sha256", lambda *a: None),
            mock.patch.object(setup, "run", fake_tokenizer_run),
            mock.patch.object(setup, "build_inkling2_hip_helper", fake_build_helper),
            mock.patch.object(setup, "write_run_script", lambda tag, cfg, port, *_: t / f"run-{tag}.sh"),
            mock.patch.object(setup, "start", lambda *a, **k: 0),
            mock.patch.dict(sys.modules, {"gguf_reader": types.SimpleNamespace(
                GGUFFile=lambda p: types.SimpleNamespace(
                    tensors=[types.SimpleNamespace(name="blk.0.ffn_up_exps.weight")],
                    metadata={}))}),
            mock.patch.object(sys, "argv", ["setup.py", "--models-dir", str(t / "models"), *argv]
                              + (["--yes"] if answers is None else [])),
            mock.patch("builtins.input", fake_input),
            *extra,
        ]
        out = io.StringIO()
        code = None
        with contextlib.ExitStack() as st:
            for p in patches:
                st.enter_context(p)
            with contextlib.redirect_stdout(out):
                try:
                    code = setup.main()
                except SystemExit as e:
                    code = e.code
        written = sorted(t.glob("strata-*.json"), key=lambda p: p.stat().st_mtime)
        cfg = None
        if written and code == 0:
            cfg = normalize(json.loads(written[-1].read_text(encoding="utf-8")), t)
        return code, out.getvalue(), cfg, asked


class TestInkling2Setup(unittest.TestCase):
    """Inkling 2 Mini setup: --family inkling2 with --yes, 0 questions, config asserted."""

    def _amd(self):
        return [{"index": 0, "name": "AMD Radeon Pro V620", "vram_gb": 32.0, "arch": "gfx1030",
                 "driver": "6.3.6", "pci_id": "1002:73a3"}]

    def _nvidia(self):
        return [card(0, "NVIDIA GeForce RTX 4060", 15.8, "89")]

    def test_yes_zero_questions(self):
        """Under --yes, inkling setup asks 0 questions."""
        code, text, cfg, asked = inkling_install(
            63.7, self._nvidia(), self._amd(),
            ["--family", "inkling2", "--no-start"])
        self.assertEqual(code, 0, f"setup failed: {text[-500:]}")
        self.assertEqual(asked, [], f"expected 0 questions under --yes, got: {asked}")

    def test_config_contents(self):
        """The written config has the right args for the native engine."""
        code, text, cfg, asked = inkling_install(
            63.7, self._nvidia(), self._amd(),
            ["--family", "inkling2", "--no-start"])
        self.assertEqual(code, 0, f"setup failed: {text[-500:]}")
        self.assertIsNotNone(cfg, "no config was written")
        self.assertIn("--inkling2", cfg["args"])
        self.assertIn("--helper-worker", cfg["args"])
        self.assertIn("--helper-device", cfg["args"])
        self.assertIn("--kv", cfg["args"])
        self.assertIn("int8", cfg["args"])
        self.assertIn("--max-context", cfg["args"])
        self.assertIn("32768", cfg["args"])
        self.assertIn("helper-device", " ".join(cfg["args"]))
        # helper-device 0
        hw_idx = cfg["args"].index("--helper-device")
        self.assertEqual(cfg["args"][hw_idx + 1], "0")
        # model name
        self.assertEqual(cfg["model_name"], "inkling-2-mini-q4_k_xl")
        # tokenizer path
        self.assertIn("tokenizer", cfg)
        self.assertIn("tokenizer", cfg["tokenizer"])
        # port
        self.assertEqual(cfg["port"], 8082)

    def test_model_choice_default(self):
        """With no --model, the default is I2-Q4_K_XL."""
        code, text, cfg, asked = inkling_install(
            63.7, self._nvidia(), self._amd(),
            ["--family", "inkling2", "--no-start"])
        self.assertEqual(code, 0)
        gguf_arg = cfg["args"][cfg["args"].index("--inkling2") + 1]
        self.assertIn("Q4_K_XL", gguf_arg)

    def test_explicit_model(self):
        """--model I2-Q4_K_XL selects that size."""
        code, text, cfg, asked = inkling_install(
            63.7, self._nvidia(), self._amd(),
            ["--family", "inkling2", "--model", "I2-Q4_K_XL", "--no-start"])
        self.assertEqual(code, 0)
        gguf_arg = cfg["args"][cfg["args"].index("--inkling2") + 1]
        self.assertIn("Q4_K_XL", gguf_arg)

    def test_explicit_context(self):
        """--context 65536 sets the context in the config."""
        code, text, cfg, asked = inkling_install(
            63.7, self._nvidia(), self._amd(),
            ["--family", "inkling2", "--context", "65536", "--no-start"])
        self.assertEqual(code, 0)
        ctx_idx = cfg["args"].index("--max-context")
        self.assertEqual(cfg["args"][ctx_idx + 1], "65536")

    def test_no_amd_fails(self):
        """Inkling 2 needs an AMD GPU for the HIP helper."""
        code, text, cfg, asked = inkling_install(
            63.7, self._nvidia(), [],
            ["--family", "inkling2", "--no-start"])
        self.assertNotEqual(code, 0)
        self.assertIn("AMD", text)

    def test_wrong_model_fails(self):
        """--model I2-Q8_K_XL is not in the installer yet (argparse rejects it)."""
        code, text, cfg, asked = inkling_install(
            63.7, self._nvidia(), self._amd(),
            ["--family", "inkling2", "--model", "I2-Q8_K_XL", "--no-start"])
        self.assertNotEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
