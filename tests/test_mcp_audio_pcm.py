"""Local regression tests; importing this suite does not contact Colab."""

import importlib.util
import ast
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Dict
from types import SimpleNamespace
import unittest

import numpy as np
import soundfile as sf


MODULE = Path(__file__).resolve().parents[1] / "omnivoice/mcp/audio_pcm.py"
SPEC = importlib.util.spec_from_file_location("mcp_audio_pcm_under_test", MODULE)
PCM = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PCM)


class PcmBoundaryTests(unittest.TestCase):
    def test_int16_is_not_scaled_twice(self):
        samples = np.array([-32768, -1001, -1000, 0, 1, 1000, 1001, 32767], dtype=np.int16)
        np.testing.assert_array_equal(PCM.to_pcm16(samples), samples)

    def test_float_is_quantized_once(self):
        samples = np.array([-2, -1, -0.5, 0, 0.5, 1, 2], dtype=np.float32)
        np.testing.assert_array_equal(PCM.to_pcm16(samples), [-32768, -32768, -16384, 0, 16384, 32767, 32767])

    def test_single_channel_axis_is_removed(self):
        self.assertEqual(PCM.to_pcm16(np.zeros((8, 1), dtype=np.int16)).shape, (8,))

    def test_stereo_is_preserved(self):
        source = np.array([[1001, -1001], [32767, -32768]], dtype=np.int16)
        np.testing.assert_array_equal(PCM.to_pcm16(source), source)

    def test_bad_samples_fail_closed(self):
        for source in [np.array([]), np.array([np.nan]), np.array([np.inf]), np.zeros((2, 2, 2)), np.zeros((2, 9))]:
            with self.subTest(shape=source.shape):
                with self.assertRaises(ValueError):
                    PCM.to_pcm16(source)

    def test_unexpected_integer_format_is_not_guessed(self):
        with self.assertRaises(TypeError):
            PCM.to_pcm16(np.array([1000], dtype=np.int32))


class McpSynthesisBoundaryTests(unittest.TestCase):
    """Compile just the API functions with an offline fake Colab client.

    No app imports, torch deserialization, voice profiles or network access.
    """

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="omnivoice-pcm-api-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name in ["one", "two"]:
            (self.root / (name + ".pt")).write_bytes(b"OFFLINE TEST PLACEHOLDER; NEVER DESERIALIZED")
        self.samples = np.array([-12001, -1001, 0, 1001, 12001], dtype=np.int16)
        owner = self

        class FakeClient:
            def is_configured(self): return True
            def generate(self, text, **kwargs): return owner.samples.copy(), 24000

        namespace = {"np": np, "sf": sf, "os": os, "re": re, "time": time,
                     "torch": SimpleNamespace(load=lambda *a, **kw: object()),
                     "get_colab_client": lambda *a: FakeClient(),
                     "get_voices_dir": lambda: str(self.root), "get_outputs_dir": lambda: str(self.root),
                     "detect_text_language": lambda text: "ja", "OmniVoiceGenerationConfig": SimpleNamespace,
                     "to_pcm16": PCM.to_pcm16}
        source = MODULE.parent / "core.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in {"api_synthesize_text", "api_synthesize_dialogue"}]
        exec(compile(ast.Module(body=body, type_ignores=[]), str(source), "exec"), namespace)
        self.api: Dict[str, Any] = namespace

    def test_text_api_preserves_client_pcm(self):
        output = self.root / "text.wav"
        synthesize_text: Any = self.api["api_synthesize_text"]
        result = synthesize_text("日本語のテスト", "one", output_file_path=str(output), language="ja")
        self.assertEqual(result["status"], "success", result)
        audio, rate = sf.read(str(output), dtype="int16")
        self.assertEqual(rate, 24000)
        np.testing.assert_array_equal(audio, self.samples)

    def test_dialogue_api_preserves_each_pcm_turn(self):
        output = self.root / "dialogue.wav"
        synthesize_dialogue: Any = self.api["api_synthesize_dialogue"]
        result = synthesize_dialogue("1: 最初。\n2: 次です。", "one", "two", output_file_path=str(output))
        self.assertEqual(result["status"], "success", result)
        audio, _ = sf.read(str(output), dtype="int16")
        np.testing.assert_array_equal(audio[:len(self.samples)], self.samples)
        np.testing.assert_array_equal(audio[-len(self.samples):], self.samples)

    def test_unexpected_client_format_returns_error(self):
        self.samples = self.samples.astype(np.int32)
        output = self.root / "invalid.wav"
        synthesize_text: Any = self.api["api_synthesize_text"]
        result = synthesize_text("テスト", "one", output_file_path=str(output), language="ja")
        self.assertEqual(result["status"], "error")
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
