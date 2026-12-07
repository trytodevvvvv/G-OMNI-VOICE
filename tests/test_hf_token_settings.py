import os
import json
import tempfile
import unittest
from unittest.mock import patch, MagicMock

from omnivoice.utils.colab_client import (
    mask_hf_token,
    sync_hf_token_env,
    get_saved_hf_token,
    get_auto_inject_hf_token,
    inject_hf_token_into_script,
    export_notebook_with_token,
    verify_hf_token,
)


class TestHfTokenSettings(unittest.TestCase):
    def test_mask_hf_token(self):
        self.assertEqual(mask_hf_token(""), "")
        self.assertEqual(mask_hf_token("hf_1234567890abcdef"), "hf_123...cdef")
        self.assertEqual(mask_hf_token("hf_12345"), "hf_...45")

    def test_config_persistence_and_env_sync(self):
        orig_hf = os.environ.get("HF_TOKEN")
        orig_hub = os.environ.get("HUGGING_FACE_HUB_TOKEN")
        try:
            with tempfile.TemporaryDirectory() as tmp:
                cfg_dir = os.path.join(tmp, "user_data", "omnivoice")
                os.makedirs(cfg_dir, exist_ok=True)
                cfg_path = os.path.join(cfg_dir, "config.json")
                with open(cfg_path, "w", encoding="utf-8") as f:
                    json.dump({"hf_token": "hf_test_demo_token_9999", "auto_inject_hf_token": False}, f)

                self.assertEqual(get_saved_hf_token(base_dir=tmp), "hf_test_demo_token_9999")
                self.assertFalse(get_auto_inject_hf_token(base_dir=tmp))

                sync_hf_token_env("hf_test_demo_token_9999")
                self.assertEqual(os.environ.get("HF_TOKEN"), "hf_test_demo_token_9999")
                self.assertEqual(os.environ.get("HUGGING_FACE_HUB_TOKEN"), "hf_test_demo_token_9999")

                sync_hf_token_env("")
                self.assertIsNone(os.environ.get("HF_TOKEN"))
        finally:
            if orig_hf is not None:
                os.environ["HF_TOKEN"] = orig_hf
            else:
                os.environ.pop("HF_TOKEN", None)
            if orig_hub is not None:
                os.environ["HUGGING_FACE_HUB_TOKEN"] = orig_hub
            else:
                os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)

    def test_inject_hf_token_lf_and_crlf(self):
        sample_lf = 'a = 1\nHF_TOKEN = os.environ.get("HF_TOKEN", "").strip()\nb = 2\n'
        injected_lf = inject_hf_token_into_script(sample_lf, hf_token="hf_sample_abc123")
        self.assertIn('HF_TOKEN = os.environ.get("HF_TOKEN", "hf_sample_abc123").strip()', injected_lf)

        sample_crlf = 'a = 1\r\nHF_TOKEN = os.environ.get("HF_TOKEN", "").strip()\r\nb = 2\r\n'
        injected_crlf = inject_hf_token_into_script(sample_crlf, hf_token="hf_sample_abc123")
        self.assertIn('HF_TOKEN = os.environ.get("HF_TOKEN", "hf_sample_abc123").strip()', injected_crlf)

    def test_export_notebook_keeps_source_clean(self):
        fake_tok = "hf_export_unit_test_token_777"
        with tempfile.TemporaryDirectory() as tmp_out:
            out_colab = export_notebook_with_token(target="colab", hf_token=fake_tok, output_dir=tmp_out)
            self.assertTrue(os.path.exists(out_colab))
            with open(out_colab, "r", encoding="utf-8") as f:
                nb = json.load(f)
            joined = "".join("".join(c.get("source", [])) for c in nb.get("cells", []))
            self.assertIn(fake_tok, joined)

            # File nguồn trong colab/ tuyệt đối không chứa token vừa xuất
            root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            with open(os.path.join(root, "colab", "OmniVoice_Colab_Server.ipynb"), "r", encoding="utf-8") as f:
                raw_src = f.read()
            self.assertNotIn(fake_tok, raw_src)

    def test_verify_hf_token_states(self):
        with patch("omnivoice.utils.colab_client.requests.get") as mock_get:
            # 1. Valid key + repo access OK
            r_who = MagicMock(status_code=200)
            r_who.json.return_value = {"name": "trytodevvvvv"}
            r_repo = MagicMock(status_code=200)
            mock_get.side_effect = [r_who, r_repo]
            res_ok = verify_hf_token("hf_valid_token")
            self.assertEqual(res_ok["status"], "ok")
            self.assertTrue(res_ok["valid"])
            self.assertTrue(res_ok["repo_access"])
            self.assertEqual(res_ok["username"], "trytodevvvvv")

            # 2. Valid key + gated repo (403)
            r_who2 = MagicMock(status_code=200)
            r_who2.json.return_value = {"name": "trytodevvvvv"}
            r_repo2 = MagicMock(status_code=403)
            mock_get.side_effect = [r_who2, r_repo2]
            res_gated = verify_hf_token("hf_valid_no_agree")
            self.assertEqual(res_gated["status"], "gated")
            self.assertTrue(res_gated["valid"])
            self.assertFalse(res_gated["repo_access"])

            # 3. Invalid key (401)
            r_who3 = MagicMock(status_code=401)
            mock_get.side_effect = [r_who3]
            res_bad = verify_hf_token("hf_bad")
            self.assertEqual(res_bad["status"], "invalid")
            self.assertFalse(res_bad["valid"])


if __name__ == "__main__":
    unittest.main()
