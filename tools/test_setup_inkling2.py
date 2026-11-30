"""Tests for Inkling 2 Mini support: a separate llama.cpp pin/engine, its pinned GGUFs, and the config that
starts llama-server instead of strata --serve.  No network, no compiler, no model download.

    python -m unittest tools.test_setup_inkling2
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import setup  # noqa: E402
from test_setup_golden import PROFILES, install  # noqa: E402


class Pins(unittest.TestCase):
    def test_a_separate_llama_cpp_pin_and_source_folder(self):
        self.assertNotEqual(setup.LLAMA_SERVER_COMMIT, setup.LLAMA_CPP_COMMIT)
        self.assertIn(setup.LLAMA_SERVER_COMMIT, setup.LLAMA_SERVER_ZIP)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "source.zip"
            prefix = "llama.cpp-" + setup.LLAMA_SERVER_COMMIT
            with zipfile.ZipFile(src, "w") as z:
                z.writestr(prefix + "/ggml/CMakeLists.txt", "ggml")
                z.writestr(prefix + "/gguf-py/fixture.txt", "gguf")
            with contextlib.ExitStack() as st:
                st.enter_context(mock.patch.object(setup, "ROOT", root))
                st.enter_context(mock.patch.object(setup, "LLAMA_SERVER_ZIP", str(src)))
                st.enter_context(mock.patch.object(setup.urllib.request, "urlopen",
                                                  side_effect=AssertionError("network")))
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    got = setup.get_llama_cpp(setup.LLAMA_SERVER_COMMIT)
            self.assertEqual(got, root / "third_party" / "llama.cpp-server")
            self.assertTrue((got / "ggml" / "CMakeLists.txt").is_file())
            self.assertFalse((root / "third_party" / "llama.cpp").exists())

    def test_every_inkling_file_is_pinned(self):
        self.assertRegex(setup.FAMILIES["inkling2"]["hf"], r"/resolve/[0-9a-f]{40}/")
        for name, (size, sha) in setup.INKLING2_FILES.items():
            with self.subTest(name=name):
                self.assertGreater(size, 0)
                self.assertRegex(sha, r"^[0-9a-f]{64}$")
        for m in ("I2-IQ1_S", "I2-Q2_K_XL", "I2-Q3_K_XL", "I2-Q4_K_XL", "I2-Q8_K_XL"):
            self.assertEqual(setup.MODELS[m]["families"], ("inkling2",))
            self.assertIn("Inkling-2-Mini-UD-" + m[3:] + ".gguf", setup.INKLING2_FILES)

    def test_strata_size_checks_ignore_inkling(self):
        self.assertFalse({"inkling2"} & {f for m, d in setup.STRATA_MODELS.items()
                                         for f in d.get("families", ())})


class Command(unittest.TestCase):
    def test_llama_server_command_uses_the_config_flags(self):
        cfg = {"exe": "/opt/llama-server", "args": ["-m", "/models/i2.gguf", "-c", "32768"],
               "host": "0.0.0.0", "api_key": "secret"}
        self.assertEqual(setup.llama_server_cmd(cfg, 9090),
                         ["/opt/llama-server", "-m", "/models/i2.gguf", "-c", "32768",
                          "--host", "0.0.0.0", "--port", "9090", "--api-key", "secret"])
        self.assertEqual(setup.llama_server_cmd({k: v for k, v in cfg.items() if k != "api_key"})[-2:],
                         ["--port", "8080"])

    def test_run_script_starts_llama_server_directly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / "strata-i2-q4_k_xl.json"
            cfg = {"server": "llama-server", "exe": str(root / "llama-server"),
                   "args": ["-m", "/models/i2.gguf"], "port": 8081}
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
            with mock.patch.object(setup, "ROOT", root):
                script = setup.write_run_script("i2-q4_k_xl", cfg_path, 8081)
            text = script.read_text(encoding="utf-8")
            self.assertIn('"' + cfg["exe"] + '"', text)
            self.assertIn('"--port" "8081"', text)
            self.assertNotIn("serve/server.py", text)

    def test_start_launches_llama_server_not_the_strata_proxy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root / "llama-server"
            gguf = root / "i2.gguf"
            exe.write_bytes(b"")
            gguf.write_bytes(b"")
            cfg = {"server": "llama-server", "exe": str(exe), "args": ["-m", str(gguf), "-c", "32768"],
                   "model_name": "inkling-2-mini-q4_k_xl", "port": 8082}
            cfg_path = root / "strata-i2.json"
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
            with mock.patch.object(setup, "ROOT", root), \
                    mock.patch.object(setup.subprocess, "call", return_value=0) as call:
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    self.assertEqual(setup.start(cfg_path, 8082), 0)
            cmd = call.call_args[0][0]
            self.assertEqual(cmd[0], str(exe))
            self.assertEqual(cmd[cmd.index("--port") + 1], "8082")
            self.assertEqual(cmd[cmd.index("--host") + 1], "127.0.0.1")
            self.assertNotIn("--serve", cmd)
            self.assertIn("does NOT provide Strata's Monitor", out.getvalue())


class Install(unittest.TestCase):
    def build_patch(self, tmp):
        return mock.patch.object(setup, "build_llama_server", return_value=Path(tmp) / "llama-server")

    def test_setup_builds_and_configures_the_server(self):
        with tempfile.TemporaryDirectory() as tmp, self.build_patch(tmp):
            code, out, cfg, asked = install(*PROFILES["64GB-1x32GB"],
                                            ["--family", "inkling2", "--no-start"])
            self.assertEqual(code, 0, out)
            self.assertEqual(cfg["server"], "llama-server")
            self.assertEqual(cfg["args"][cfg["args"].index("-c") + 1], "32768")
            self.assertIn("--mmproj", cfg["args"])
            self.assertIn("draft-dspark", cfg["args"])
            self.assertEqual(cfg["args"][cfg["args"].index("--temp") + 1], "1.0")
            self.assertIn("Inkling 2 Mini", out)
            self.assertEqual(asked, [])

    def test_no_draft_skips_the_drafter_file(self):
        with tempfile.TemporaryDirectory() as tmp, self.build_patch(tmp):
            code, out, cfg, _ = install(*PROFILES["64GB-1x32GB"],
                                        ["--family", "inkling2", "--no-draft", "--no-start"])
            self.assertEqual(code, 0, out)
            self.assertNotIn("--spec-type", cfg["args"])
            self.assertNotIn("--spec-draft-model", cfg["args"])

    def test_an_explicit_inkling_size_selects_its_gguf(self):
        with tempfile.TemporaryDirectory() as tmp, self.build_patch(tmp):
            code, out, cfg, _ = install(*PROFILES["64GB-1x32GB"],
                                        ["--family", "inkling2", "--model", "I2-Q8_K_XL", "--no-start"])
            self.assertEqual(code, 0, out)
            self.assertTrue(any("Inkling-2-Mini-UD-Q8_K_XL.gguf" in x for x in cfg["args"]))

    def test_a_strata_size_is_refused_for_inkling(self):
        code, out, cfg, _ = install(*PROFILES["64GB-1x32GB"],
                                    ["--family", "inkling2", "--model", "Q2_0", "--no-start"])
        self.assertEqual(code, 1)
        self.assertIn("Inkling 2 Mini has no Q2_0 size", out)
        self.assertIsNone(cfg)


if __name__ == "__main__":
    unittest.main()
