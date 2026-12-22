import unittest
import numpy as np

from omnivoice.utils.audio_qa import (
    detect_internal_silence_glitches,
    score_asr_transcript,
    evaluate_audio_qa,
)


class TestAutoQA(unittest.TestCase):
    def _make_speech(self, dur_s: float, sr: int = 24000) -> np.ndarray:
        t = np.arange(int(dur_s * sr)) / sr
        return (0.25 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)

    def _make_silence(self, dur_s: float, sr: int = 24000) -> np.ndarray:
        return np.zeros(int(dur_s * sr), dtype=np.float32)

    def test_layer1_catches_mid_phrase_pause_without_comma(self):
        sr = 24000
        # 0.41s hard pause inside a sentence with zero commas (like "phán | quyết")
        bad_wav = np.concatenate([
            self._make_speech(1.2, sr),
            self._make_silence(0.41, sr),
            self._make_speech(1.2, sr),
        ])
        res = detect_internal_silence_glitches(
            bad_wav, sr, "Và đây là Bản tin bóng đá sáng ngày bảy tháng mười hai."
        )
        self.assertFalse(res["passed"])
        self.assertIn("mid_phrase_pause_no_comma", str(res["reason"]))

        # Clean fluent sentence with no internal gap >= 0.28s passes
        good_wav = self._make_speech(2.4, sr)
        res_ok = detect_internal_silence_glitches(
            good_wav, sr, "Và đây là Bản tin bóng đá sáng ngày bảy tháng mười hai."
        )
        self.assertTrue(res_ok["passed"])

    def test_layer2_catches_dropped_phay_tram_and_stutter(self):
        # 1. Dropped 'phẩy' (7,4 -> "7 4") must FAIL
        r_bad_dec = score_asr_transcript(
            "còn Yaya Toure nhận thêm bảy phẩy bốn triệu bảng không kê khai.",
            "còn Yaya Toure nhận thêm 7 4 triệu bảng không kê khai",
        )
        self.assertFalse(r_bad_dec["passed"])
        self.assertIn("missing_decimal_phay", r_bad_dec["reasons"])

        # Proper decimal (either "7,4" or "bảy phẩy bốn") must PASS
        r_ok_dec1 = score_asr_transcript(
            "còn Yaya Toure nhận thêm bảy phẩy bốn triệu bảng không kê khai.",
            "còn Yaya Toure nhận thêm 7,4 triệu bảng không kê khai",
        )
        self.assertTrue(r_ok_dec1["passed"])

        # 2. Dropped 'trăm' (958 -> "9 58") must FAIL, while "958" passes
        r_bad_hun = score_asr_transcript(
            "toàn văn phán quyết chín trăm năm mươi tám trang vụ vi phạm tài chính",
            "toàn văn phán quyết 9 58 trang vụ vi phạm tài chính",
        )
        self.assertFalse(r_bad_hun["passed"])
        self.assertIn("missing_hundred_tram", r_bad_hun["reasons"])

        r_ok_hun = score_asr_transcript(
            "toàn văn phán quyết chín trăm năm mươi tám trang vụ vi phạm tài chính",
            "toàn văn phán quyết 958 trang vụ vi phạm tài chính",
        )
        self.assertTrue(r_ok_hun["passed"])

        # 3. Stutter repetition ("Sunday Sunday") must FAIL
        r_stutter = score_asr_transcript(
            "Trong khi đó, tờ The Sun on Sunday bất ngờ tung tin đồn Phil Foden.",
            "Trong khi đó, tờ The Sun on Sunday Sunday bất ngờ tung tin đồn Phil Foden.",
        )
        self.assertFalse(r_stutter["passed"])
        self.assertTrue(any("stutter_repeat" in x for x in r_stutter["reasons"]))

    def test_unified_evaluate_retry_hints_and_real_wav_detection(self):
        sr = 24000
        # Pause-only defect should hint 'resynthesize' (never speed-compressing)
        pause_wav = np.concatenate([
            self._make_speech(1.0, sr),
            self._make_silence(0.41, sr),
            self._make_speech(1.0, sr),
        ])
        res = evaluate_audio_qa(
            pause_wav,
            sr,
            "Và đây là Bản tin bóng đá sáng ngày bảy tháng mười hai.",
            asr_text="Và đây là Bản tin bóng đá sáng ngày 7 tháng 12.",
        )
        self.assertFalse(res["passed"])
        self.assertEqual(res["retry_hint"], "resynthesize")

        # ASR defect should hint 'resynthesize'
        good_wav = self._make_speech(2.0, sr)
        res_asr = evaluate_audio_qa(
            good_wav,
            sr,
            "còn Yaya Toure nhận thêm bảy phẩy bốn triệu bảng không kê khai.",
            asr_text="còn Yaya Toure nhận thêm 7 4 triệu bảng không kê khai",
        )
        self.assertFalse(res_asr["passed"])
        self.assertEqual(res_asr["retry_hint"], "resynthesize")

    def test_layer2_v8_catches_swallowed_clubs_scores_years_without_false_positives(self):
        # 1. File #1 regression: swallowed "Arsenal hòa Tottenham một đều" -> "Asnon hòa tốt Ammoud đều"
        r_f1 = score_asr_transcript(
            "Đơ-bi Bắc London lần thứ hai trăm khép lại đầy kịch tính, khi Gabriel Magalyes đánh đầu giải cứu Arsenal hòa Tottenham một đều, sau siêu phẩm ngả bàn đèn của Mohammed Kudus.",
            "Đờ bí bắc lần đơn lần thứ 200 khép lại đầy kịch tính khi Gabriel Magalius đánh đầu giải cứu Asnon hòa tốt Ammoud đều sau siêu phẩm ngã ban đen của Mohammed Qudus.",
        )
        self.assertFalse(r_f1["passed"])
        self.assertTrue(any("garbled_name" in x for x in r_f1["reasons"]))
        self.assertTrue(any("garbled_score" in x for x in r_f1["reasons"]))

        # 2. File #50 regression: dropped 'trăm' in year 2028 -> Whisper outputs "2020-28"
        r_f50 = score_asr_transcript(
            "Trong khi đó, tại Belfast ngày sáu tháng mười hai, lễ bốc thăm vòng loại Euro hai nghìn không trăm hai mươi tám xác định các bảng đấu khởi tranh từ tháng ba năm hai nghìn không trăm hai mươi bảy.",
            "Trong khi đó tại Belfast ngày 6 tháng 12 lễ bốc thăm vòng loại Euro 2020-28 xác định các bản đấu khởi tranh từ tháng 3 năm 2027.",
        )
        self.assertFalse(r_f50["passed"])
        self.assertIn("missing_hundred_tram", r_f50["reasons"])

        # 3. File #72 regression: "A-xi Milan" misread as "CC Milan"
        r_f72 = score_asr_transcript(
            "Theo tin đồn chuyển nhượng từ truyền thông Italy như Il Corriere dello Sport và Sport Mediaset, A-xi Milan đang theo sát đội trưởng Bruno Fernandes.",
            "Theo tin đồn chuyển nhượng từ truyền thông Italy như Il Corriere dello Sport và Sport Mediaset, CC Milan đang theo sát đội trưởng Bruno Fernandes.",
        )
        self.assertFalse(r_f72["passed"])
        self.assertTrue(any("ac_milan" in x for x in r_f72["reasons"]))

        # 4. Zero false positives on legitimate Vietnamese reduplications & '%'
        r_song = score_asr_transcript(
            "Song song, nhà báo Fabrizio Romano tiết lộ Milan sẵn sàng chi 80 triệu euro.",
            "Xong xong nhà báo Fabrizio Romano tiết lộ Milan sẵn sàng chi 80 triệu euro.",
        )
        self.assertTrue(r_song["passed"])

        r_ngay = score_asr_transcript(
            "Phiên kháng cáo dự kiến mở màn ngay ngày bảy tháng mười hai tại London.",
            "Phiên kháng cáo dự kiến mở màn ngày ngày mùng 7 tháng 12 tại London.",
        )
        self.assertTrue(r_ngay["passed"])

        r_pct = score_asr_transcript(
            "Thầy trò huấn luyện viên Niko Kovac kiểm soát bóng sáu mươi ba phần trăm và sớm định đoạt trận đấu.",
            "Thầy trò huấn luyện viên Niko Kovac kiểm soát bóng 63% và sớm định đoạt trận đấu.",
        )
        self.assertTrue(r_pct["passed"])

    def test_soft_breath_commas_and_v8_lexicon(self):
        from omnivoice.utils.non_verbal import preprocess_script_for_tts

        long_sent = (
            "Derby Bắc London lần thứ 200 khép lại đầy kịch tính "
            "khi Gabriel Magalhaes đánh đầu giải cứu Arsenal hòa Tottenham 1-1 "
            "sau siêu phẩm ngả bàn đèn của Mohammed Kudus."
        )
        out = preprocess_script_for_tts(long_sent, language="Vietnamese")
        # V3 English-Native Hybrid & Zero Fake Commas: respells hard non-English names,
        # normalizes numbers/scores, and does NOT inject fake commas before 'khi'/'sau'
        self.assertIn("Gabriel Magalyes", out)
        self.assertIn("một đều", out)
        self.assertNotIn(", khi Gabriel Magalyes", out)
        self.assertNotIn(", sau siêu phẩm", out)

        # Extra-long >= 36-word comma-free clause gets soft breath comma before strong transition conjunction
        extra_long = (
            "Đội bóng thành London đã dồn toàn lực tấn công suốt hơn tám mươi phút thi đấu chính thức "
            "nhằm tìm kiếm bàn thắng gỡ hòa trên sân khách trước sự cổ vũ cuồng nhiệt của hàng vạn khán giả "
            "tuy nhiên hàng phòng ngự đối phương vẫn đứng vững trước mọi đợt lên bóng dồn dập cho tới tận cuối trận."
        )
        out_extra = preprocess_script_for_tts(extra_long, language="Vietnamese")
        self.assertIn(", tuy nhiên", out_extra)

        # Short sentence without comma stays untouched
        short_sent = "Và đây là Bản tin bóng đá sáng ngày 7 tháng 12."
        self.assertNotIn(",", preprocess_script_for_tts(short_sent, language="Vietnamese"))

        # English-Native Hybrid keeps English clubs/media clean without awkward Vietnamization
        out_lex = preprocess_script_for_tts("AC Milan, LPBank V-League và Football Insider", language="Vietnamese")
        self.assertIn("AC Milan", out_lex)
        self.assertIn("Football Insider", out_lex)

        # Clean chunking never splits compound words ("phán | quyết") across chunk boundaries
        from omnivoice.utils.text import chunk_text_punctuation
        s2 = (
            "Trong khi đó, Ngoại hạng Anh gây chấn động khi công bố toàn văn phán quyết 958 trang "
            "vụ vi phạm tài chính của Manchester City, chỉ đích danh hàng loạt lãnh đạo cấp cao trước phiên kháng cáo."
        )
        out_s2 = preprocess_script_for_tts(s2, language="Vietnamese")
        chunks_s2 = chunk_text_punctuation(out_s2, chunk_len=108, min_chunk_len=22)
        self.assertTrue(len(chunks_s2) >= 2)
        for ch in chunks_s2:
            self.assertFalse(ch.rstrip().endswith("phán"))
            self.assertFalse(ch.lstrip().startswith("quyết"))

    def test_v9_micro_pauses_and_202x_year_glitch(self):
        sr = 24000
        # 3 choppy 0.20s micro-pauses inside a single comma-free chunk must FAIL
        choppy_wav = np.concatenate([
            self._make_speech(0.7, sr),
            self._make_silence(0.20, sr),
            self._make_speech(0.7, sr),
            self._make_silence(0.20, sr),
            self._make_speech(0.7, sr),
            self._make_silence(0.20, sr),
            self._make_speech(0.7, sr),
        ])
        res_chop = detect_internal_silence_glitches(
            choppy_wav, sr, "khi công bố toàn văn phán quyết chín trăm năm mươi tám trang"
        )
        self.assertFalse(res_chop["passed"])
        self.assertIn("choppy_micro_pauses", str(res_chop["reason"]))

        # File #72 regression: 2027 swallowed into 2007 must FAIL
        r_yr = score_asr_transcript(
            "A-xi Milan đang theo sát đội trưởng Bruno Fernandes cho mùa hè hai nghìn không trăm hai mươi bảy.",
            "A-xi Milan đang theo sát đội trưởng Bruno Fernandes cho mùa hè 2007.",
        )
        self.assertFalse(r_yr["passed"])
        self.assertIn("garbled_year(202x)", r_yr["reasons"])

    def test_v5_english_native_pronunciation_and_short_ref_duration_clamp(self):
        from omnivoice.utils.non_verbal import preprocess_script_for_tts
        from omnivoice.utils.proper_noun_filter import classify_segment_language
        from omnivoice.utils.duration import RuleDurationEstimator

        # 1. English-native respelling for irregular UK names (Derby -> Darby, St -> Saint; Tottenham preserved cleanly in v14)
        sample = (
            "Derby Bắc London lần thứ 200, Arsenal hòa Tottenham 1-1 ngay tại St James' Park "
            "đúng giây thứ 87 phút 49 đầy khó tin."
        )
        out = preprocess_script_for_tts(sample, language="Vietnamese")
        self.assertIn("Darby", out)
        self.assertIn("Tottenham", out)
        self.assertNotIn("Tottnum", out)
        self.assertIn("Saint James' Park", out)
        self.assertIn("phút tám mươi bảy giây bốn mươi chín", out)
        self.assertNotIn("giây thứ tám mươi bảy phút", out)

        # Smart Auto Language Router still detects Tottenham & Darby as mixed VN+EN
        seg_type, foreign = classify_segment_language("Trận Darby gặp Tottenham rất hấp dẫn.")
        self.assertEqual(seg_type, "vi_en_mixed")
        self.assertIn("Darby", foreign)
        self.assertIn("Tottenham", foreign)

        # 2. Short 3s reference audio with extra silence cannot skew duration via overly low speed_factor
        est = RuleDurationEstimator()
        short_ref_text = "Bản tin bóng đá sáng nay rất nóng."  # ~8 words (~28 weight)
        target_long = (
            "Trong khi đó, Ngoại hạng Anh gây chấn động khi công bố toàn văn phán quyết "
            "chín trăm năm mươi tám trang vụ vi phạm tài chính của Manchester City."
        )
        # Even if 3s clip has 0.6s extra dead air (raw speed ~ 28/3.5 = 8.0), clamp at 12.2 keeps duration tight
        dur_3s = est.estimate_duration(target_long, short_ref_text, ref_duration=3.5)
        self.assertLess(dur_3s, 9.5)

    def test_v6_pitch_spike_detector_and_leipzig_respelling(self):
        from omnivoice.utils.audio_qa import detect_pitch_spike_glitches, evaluate_audio_qa
        from omnivoice.utils.non_verbal import preprocess_script_for_tts

        # 1. German 'ei' clubs respelled to English-native phonetics while Manchester United stays intact
        s = "Manchester United tiếp đón RB Leipzig, còn Eintracht Frankfurt gặp Freiburg."
        out = preprocess_script_for_tts(s, language="Auto")
        self.assertIn("Manchester United", out)
        self.assertIn("RB Lipezig", out)
        self.assertIn("Aintrakht Frankfurt", out)
        self.assertIn("Fryburg", out)

        # 2. Steady 160Hz broadcast voice -> PASS
        sr = 24000
        t_clean = np.arange(int(3.0 * sr)) / sr
        f_clean = 160.0 + 18.0 * np.sin(2.0 * np.pi * 1.5 * t_clean)
        phase_clean = 2.0 * np.pi * np.cumsum(f_clean) / sr
        wav_clean = (0.25 * np.sin(phase_clean) + 0.08 * np.sin(2.0 * phase_clean)).astype(np.float32)
        res_clean = detect_pitch_spike_glitches(wav_clean, sr)
        self.assertTrue(res_clean["passed"], f"Clean steady voice should pass: {res_clean}")

        # 3. Severe rollercoaster pitch jump (160Hz -> 305Hz -> 105Hz -> 310Hz -> 105Hz) -> FAIL
        def _tone(freq, dur):
            tt = np.arange(int(dur * sr)) / sr
            return (0.25 * np.sin(2.0 * np.pi * freq * tt) + 0.06 * np.sin(4.0 * np.pi * freq * tt)).astype(np.float32)

        wav_spike = np.concatenate([
            _tone(160.0, 0.80),
            _tone(305.0, 0.25),
            _tone(105.0, 0.25),
            _tone(310.0, 0.25),
            _tone(105.0, 0.25),
            _tone(160.0, 1.20),
        ])
        res_spike = detect_pitch_spike_glitches(wav_spike, sr)
        self.assertFalse(res_spike["passed"], f"Severe pitch spike must fail: {res_spike}")
        self.assertIn("pitch_spike", str(res_spike["reason"]))

        eval_spike = evaluate_audio_qa(wav_spike, sr, "Manchester United gặp Lipezig tại sân nhà.", asr_text=None)
        self.assertFalse(eval_spike["passed"])
        self.assertTrue(any(str(r).startswith("pitch_spike") for r in eval_spike["reasons"]))

    def test_v9_whisper_proper_aliases_and_breath_tolerance(self):
        # Whisper Vietnamese phonetic transcriptions for Etihad / Everton pass cleanly
        r_alias = score_asr_transcript(
            "Câu lạc bộ chủ sân Etihad sẽ tiếp đón Everton vào cuối tuần này.",
            "câu lạc bộ chủ sân ê ti hát sẽ tiếp đón e vơ tơn vào cuối tuần này",
        )
        self.assertTrue(r_alias["passed"], f"Expected Whisper aliases to pass: {r_alias}")

        # Natural 0.27s breath pause with comma inside sentence passes, avoiding false-positive QA retries
        sr = 24000
        natural_wav = np.concatenate([
            self._make_speech(1.4, sr),
            self._make_silence(0.27, sr),
            self._make_speech(1.4, sr),
        ])
        r_breath = detect_internal_silence_glitches(
            natural_wav, sr, "Với lực lượng hiện tại, Manchester United tự tin bước vào trận đấu."
        )
        self.assertTrue(r_breath["passed"], f"Natural 0.27s breath gap should pass: {r_breath}")

    def test_v14_count_aware_hundreds_and_19xx_year_integrity(self):
        # 1. Multi-year sentence where ONE year swallows 'chín trăm' (1936 -> 'một nghìn ba mươi sáu') MUST fail
        exp_multi = (
            "Ở mùa một nghìn chín trăm ba mươi, một nghìn chín trăm ba mươi mốt "
            "và một nghìn chín trăm ba mươi sáu, một nghìn chín trăm ba mươi bảy, họ đều xuống hạng."
        )
        asr_swallowed_word = (
            "ở mùa 1930 1931 và một nghìn ba mươi sáu 1937 họ đều xuống hạng"
        )
        r_sw = score_asr_transcript(exp_multi, asr_swallowed_word)
        self.assertFalse(r_sw["passed"], f"Swallowed 'chín trăm' must be caught: {r_sw}")
        self.assertIn("missing_hundred_tram", r_sw["reasons"])

        # 2. Digit-form swallowed 1936 -> 1036 MUST also be caught by garbled_year(19xx)
        asr_swallowed_digit = "ở mùa 1930 1931 và 1036 1937 họ đều xuống hạng"
        r_dig = score_asr_transcript(exp_multi, asr_swallowed_digit)
        self.assertFalse(r_dig["passed"], f"1936 -> 1036 must be caught: {r_dig}")
        self.assertIn("garbled_year(19xx)", r_dig["reasons"])

        # 3. Clean multi-year transcript passes cleanly
        asr_clean = "ở mùa 1930 1931 và 1936 1937 họ đều xuống hạng"
        r_ok = score_asr_transcript(exp_multi, asr_clean)
        self.assertTrue(r_ok["passed"], f"Clean multi-year ASR must pass: {r_ok}")


if __name__ == "__main__":
    unittest.main()
