import os
import tempfile
import unittest
import numpy as np

from omnivoice.utils.non_verbal import preprocess_script_for_tts
from omnivoice.utils.proper_noun_filter import apply_smart_proper_noun_filter
from omnivoice.utils.duration import RuleDurationEstimator, calculate_vn_en_syllable_weight
from omnivoice.utils.audio_mastering import (
    measure_speech_lufs,
    apply_youtube_broadcast_mastering,
    format_srt_timestamp,
    write_synchronized_srt,
)


class TestV4StudioUpgrades(unittest.TestCase):
    def test_match_clock_and_single_digit_day_normalization(self):
        s1 = "Manchester City đánh rơi chiến thắng trước Brentford đúng giây thứ 87:49 đầy khó tin."
        out1 = preprocess_script_for_tts(s1, language="Auto")
        self.assertIn("đúng phút tám mươi bảy giây bốn mươi chín đầy khó tin", out1)
        self.assertNotIn("giây thứ 87", out1)

        s2 = "Bản tin bóng đá sáng ngày 7 tháng 12 và phán quyết ngày 06 tháng 12, còn trận lượt về ngày 15 tháng 12."
        out2 = preprocess_script_for_tts(s2, language="Auto")
        self.assertIn("ngày mùng bảy tháng mười hai", out2)
        self.assertIn("ngày mùng sáu tháng mười hai", out2)
        self.assertIn("ngày mười lăm tháng mười hai", out2)

    def test_european_countries_respelling(self):
        sample = "Bảng đấu có Belarus, Ukraine, Luxembourg và Montenegro."
        out = apply_smart_proper_noun_filter(sample)
        self.assertIn("Belaroot", out)
        self.assertIn("Ukrayna", out)
        self.assertIn("Luksemburg", out)
        self.assertIn("Montenaygro", out)

    def test_v4_tighter_english_syllable_weight_and_short_sentence_duration(self):
        # 5 âm tiết tiếng Anh: Man-ches-ter Ci-ty -> 5 * 2.65 = 13.25
        w_mc = calculate_vn_en_syllable_weight("Manchester City")
        self.assertAlmostEqual(w_mc, 5 * 2.65, delta=0.5)

        est = RuleDurationEstimator()
        ref = "Sáng nay vừa ra khỏi nhà, tôi đã gặp một chuyện dở khóc dở cười."
        short_s = "Quả bom pháp lý này sẽ phủ bóng đen lên Etihad."
        raw_d = calculate_vn_en_syllable_weight(short_s) / (calculate_vn_en_syllable_weight(ref) / 4.0)
        est_d = est.estimate_duration(short_s, ref, 4.0)
        # Câu ngắn <= 11 từ không bị cộng thừa end_pad gây lặp âm ('bỏ bom')
        self.assertAlmostEqual(est_d, raw_d, delta=0.03)

    def test_youtube_broadcast_mastering_lufs_and_peak_ceiling(self):
        sr = 24000
        t = np.arange(int(2.0 * sr)) / sr
        # Tạo tín hiệu giọng giả lập âm lượng hơi nhỏ (-24 LUFS)
        sig = (0.06 * np.sin(2 * np.pi * 220 * t) + 0.03 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
        mastered = apply_youtube_broadcast_mastering(sig, sr, target_lufs=-14.0, peak_ceiling=0.891)
        self.assertEqual(mastered.shape, sig.shape)
        self.assertLessEqual(float(np.max(np.abs(mastered))), 0.892)
        lufs_after = measure_speech_lufs(mastered, sr)
        self.assertGreater(lufs_after, -16.0)
        self.assertLess(lufs_after, -12.0)

    def test_write_synchronized_srt(self):
        self.assertEqual(format_srt_timestamp(0.0), "00:00:00,000")
        self.assertEqual(format_srt_timestamp(65.325), "00:01:05,325")
        records = [
            {"seq": 1, "text": "Câu mở đầu bản tin.", "duration": 3.25},
            {"seq": 2, "text": "Câu thứ hai nối tiếp.", "duration": 4.50},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            srt_path = os.path.join(tmp, "subtitles_synced.srt")
            out_p = write_synchronized_srt(records, srt_path, pause_sec=0.25)
            self.assertTrue(os.path.exists(out_p))
            with open(out_p, "r", encoding="utf-8") as f:
                content = f.read()
            self.assertIn("00:00:00,000 --> 00:00:03,250", content)
            self.assertIn("00:00:03,500 --> 00:00:08,000", content)
            self.assertIn("Câu mở đầu bản tin.", content)
            self.assertIn("Câu thứ hai nối tiếp.", content)


if __name__ == "__main__":
    unittest.main()
