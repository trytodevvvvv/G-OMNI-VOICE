import os
import unittest
import tempfile
from omnivoice.utils.non_verbal import (
    NATIVE_NON_VERBAL_TAGS, TAG_ALIASES, PAUSE_PRESETS,
    normalize_script_tags, parse_inline_pronunciation,
    load_pronunciation_lexicon, save_pronunciation_lexicon,
    apply_pronunciation_lexicon, split_script_with_pauses,
    preprocess_script_for_tts
)
from omnivoice.mcp.core import api_get_non_verbal_library, api_manage_pronunciation_lexicon


class TestNonVerbal(unittest.TestCase):
    def test_native_tags_catalog(self):
        self.assertEqual(len(NATIVE_NON_VERBAL_TAGS), 13)
        self.assertIn("[laughter]", NATIVE_NON_VERBAL_TAGS)
        self.assertIn("[sigh]", NATIVE_NON_VERBAL_TAGS)
        self.assertIn("[confirmation-en]", NATIVE_NON_VERBAL_TAGS)
        self.assertIn("[question-ah]", NATIVE_NON_VERBAL_TAGS)
        self.assertIn("[surprise-wa]", NATIVE_NON_VERBAL_TAGS)
        self.assertIn("[dissatisfaction-hnn]", NATIVE_NON_VERBAL_TAGS)

    def test_tag_normalization(self):
        text = "Hello [laugh] this is great [gasp] wow [wow]! [sigh]"
        normalized = normalize_script_tags(text)
        self.assertIn("[laughter]", normalized)
        self.assertIn("[surprise-ah]", normalized)
        self.assertIn("[surprise-wa]", normalized)
        self.assertIn("[sigh]", normalized)
        self.assertNotIn("[laugh]", normalized)
        self.assertNotIn("[gasp]", normalized)

    def test_inline_pronunciation(self):
        text = "Tôi dùng {ChatGPT|Chát Gờ Pờ Tê} và {AI|Ây-Ai} để làm việc."
        result = parse_inline_pronunciation(text)
        self.assertEqual(result, "Tôi dùng Chát Gờ Pờ Tê và Ây-Ai để làm việc.")

    def test_split_script_with_pauses(self):
        # Case 1: No pauses
        segs1 = split_script_with_pauses("Câu đơn giản không có ngắt nghỉ.")
        self.assertEqual(len(segs1), 1)
        self.assertEqual(segs1[0][0], "Câu đơn giản không có ngắt nghỉ.")
        self.assertEqual(segs1[0][1], 0.0)

        # Case 2: Multi-pauses
        text2 = "Đoạn một. [pause:0.8s] Đoạn hai. [pause:1.5s] Đoạn ba. [pause]"
        segs2 = split_script_with_pauses(text2)
        self.assertEqual(len(segs2), 3)
        self.assertEqual(segs2[0], ("Đoạn một.", 0.8))
        self.assertEqual(segs2[1], ("Đoạn hai.", 1.5))
        self.assertEqual(segs2[2], ("Đoạn ba.", 0.5))

    def test_pronunciation_lexicon_file(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            lex = {"OpenAI": "Ô-Pen-Ây-Ai", "AGY": "Ây-Di-Giai"}
            ok = save_pronunciation_lexicon(lex, base_dir=tmp_dir)
            self.assertTrue(ok)

            loaded = load_pronunciation_lexicon(base_dir=tmp_dir)
            self.assertEqual(loaded["OpenAI"], "Ô-Pen-Ây-Ai")
            self.assertEqual(loaded["AGY"], "Ây-Di-Giai")

            applied = apply_pronunciation_lexicon("Mô hình của OpenAI và AGY rất mạnh.", lexicon=loaded)
            self.assertEqual(applied, "Mô hình của Ô-Pen-Ây-Ai và Ây-Di-Giai rất mạnh.")

    def test_preprocess_script_for_tts(self):
        raw_text = "Hôm nay [laugh] chúng ta bàn về {AI|Trí tuệ nhân tạo} [pause:0.5s] rất thú vị!"
        processed = preprocess_script_for_tts(raw_text)
        self.assertIn("[laughter]", processed)
        self.assertIn("Trí tuệ nhân tạo", processed)
        self.assertIn("[pause:0.5s]", processed)

    def test_mcp_non_verbal_tools(self):
        lib = api_get_non_verbal_library()
        self.assertTrue(lib["success"])
        self.assertEqual(len(lib["native_tags"]), 13)
        self.assertGreaterEqual(len(lib["pause_presets"]), 5)

        res_list = api_manage_pronunciation_lexicon(action="list")
        self.assertTrue(res_list["success"])

    def test_football_news_normalization_and_lexicon(self):
        sample = (
            "U17 Việt Nam thua Mali 0-2 ở bảng G của thầy trò HLV Cristiano Roland. "
            "Manchester United hòa 1-1 trước Sporting CP, Bruno Fernandes gỡ hòa 2-2 cho United. "
            "Liverpool thắng Club Brugge 3-0 nhờ Alexander Isak và Florian Wirtz. "
            "Shanghai Shenhua thắng Tampines Rovers 7-1, Kuching City thắng Phnom Penh Crown 3-0 ở bảng H."
        )
        processed = preprocess_script_for_tts(sample)
        self.assertIn("U mười bảy Việt Nam", processed)
        self.assertIn("Mali không hai ở bảng Gờ", processed)
        self.assertIn("huấn luyện viên Cristiano Roland", processed)
        # Chế độ Chuẩn Tiếng Anh Tự Nhiên: giữ nguyên tên tiếng Anh chuẩn, không gạch nối sát chữ 'đ'
        self.assertIn("Manchester United hòa một đều trước Sporting CP, Bruno Fernandes gỡ hòa hai đều cho United", processed)
        self.assertIn("Liverpool thắng Club Brugge ba không nhờ Alexander Isak và Florian Virts", processed)
        self.assertIn("Shanghai Shenhua thắng Tampines Rovers bảy một", processed)
        self.assertIn("Kuching City thắng Phnom Penh Crown ba không ở bảng Hát", processed)

    def test_football_news_0512_pronunciation_and_normalization(self):
        sample = (
            "Manchester United dưới thời Mauricio Pochettino, còn Amine Gouiri và Andoni Iraola. "
            "Enzo Maresca đòi Pro Ref phát băng ghi âm VAR trận hòa Arsenal 2-2, Old Trafford và Emirates. "
            "Bayern Munich gặp SC Paderborn vừa thắng Schalke 8-1, còn nữ Việt Nam thắng 4-2 ở AFC Champions League. "
            "Barcelona của Lamine Yamal, Viktor Gyökeres, Juan Cabal, Kenan Yildiz, Toulouse tại Ligue 1 và Bundesliga."
        )
        processed = preprocess_script_for_tts(sample, language=None)
        self.assertIn("Manchester United dưới thời Mauricio Pochettino", processed)
        self.assertIn("Amine Gweeri và Andoni Iraola", processed)
        self.assertIn("Enzo Maresca đòi Pro Ref phát băng ghi âm VAR trận hòa Arsenal hai đều", processed)
        self.assertIn("Old Trafford và Emirates", processed)
        self.assertIn("Bayern Munich gặp SC Paderborn vừa thắng Shalke tám một", processed)
        self.assertIn("thắng bốn hai ở AFC Champions League", processed)
        self.assertIn("Barcelona của Lamine Yamal, Viktor Gyokeres, Juan Cabal, Kenan Yildiz, Toolooz tại Ligue một và Bundesliga", processed)
        # Tuyệt đối không Việt hóa cứng các tên tiếng Anh chuẩn & không để lọt bẫy viết tắt/dấu ngoại
        self.assertNotIn("Iu-nai-tựt", processed)
        self.assertNotIn("Diu-nai-tịt", processed)
        self.assertNotIn("Tốt-từn-ham", processed)
        self.assertNotIn("I-rao-la", processed)
        self.assertNotIn("Vê-A-Rờ", processed)
        self.assertNotIn("Gyökeres", processed)

    def test_0612_romeo_lavia_scores_thousands_and_foreign_accents(self):
        sample = (
            "Roméo Lavia đá cặp Moisés Caicedo giúp Chelsea hạ Liverpool 3-0 tại Stamford Bridge, "
            "trong khi Bukayo Saka, Antoine Semenyo, Estêvão, Joshua Kimmich, Michael Olise và Lamothe ghi dấu ấn. "
            "Jack Rudoni rút ngắn 1-3 trước Manchester United của Pochettino ở sơ đồ 4-2-3-1 trước trận gặp RB Leipzig. "
            "Cristiano Ronaldo cách mốc 1.000 bàn đúng 12 bàn trước sân 100.000 chỗ vào tháng 4 cùng lứa U14 nữ, "
            "còn Ibrahim Sangaré, Lisandro Martínez và Dušan Vlahović đều đá chính với giá 60 triệu euro."
        )
        processed = preprocess_script_for_tts(sample, language="Auto")
        self.assertIn("Romeo Lavia đá cặp Moises Kaisaydo", processed)
        self.assertIn("hạ Liverpool ba không tại Stamford Bridge", processed)
        self.assertIn("Bukayo Saka, Antoine Semenyo, Estevao, Joshua Kimmik, Michael Olisay và Lamothe", processed)
        self.assertIn("rút ngắn một ba trước Manchester United", processed)
        self.assertIn("sơ đồ bốn-hai-ba-một trước trận gặp RB Leipzig", processed)
        self.assertIn("một nghìn bàn đúng mười hai bàn trước sân một trăm nghìn chỗ vào tháng tư cùng lứa U mười bốn nữ", processed)
        self.assertIn("Sangare, Lisandro Martinez và Dushan Vlahovich đều đá chính với giá sáu mươi triệu ơ-rô", processed)
        self.assertNotIn("Roméo", processed)
        self.assertNotIn("Estêvão", processed)
        self.assertNotIn("Sangaré", processed)
        self.assertNotIn("Martínez", processed)

    def test_0712_v6_clean_fixes_single_digit_comma_derby_chunking_and_silence(self):
        import numpy as np
        from omnivoice.utils.text import chunk_text_punctuation
        from omnivoice.utils.audio import remove_silence
        from omnivoice.utils.duration import RuleDurationEstimator

        # 1. Single digits before comma/period + Derby/Bournemouth/Magalhaes/Gtech + no hyphen in 'một đều'
        sample = (
            "Derby Bắc London: Gabriel Magalhaes giải cứu Arsenal hòa Tottenham 1-1 tại sân Gtech. "
            "Khác với bản tóm tắt hồi cuối tháng 9, Chelsea không bán Estevao trong tháng 1, "
            "còn Alex Scott của Bournemouth nhận điểm 8,5 và chỉ số 2,41."
        )
        processed = preprocess_script_for_tts(sample, language="Auto")
        self.assertIn("Derby Bắc London: Gabriel Magalyes giải cứu Arsenal hòa Tottenham một đều tại sân Gtech.", processed)
        self.assertIn("cuối tháng chín,", processed)
        self.assertIn("trong tháng một,", processed)
        self.assertIn("Bournmoth", processed)
        self.assertIn("tám phẩy năm", processed)
        self.assertIn("hai phẩy bốn mươi mốt", processed)
        self.assertNotIn("một-đều", processed)

        # 2. Chunker must never split 'ngày sáu tháng | mười hai' or glue 'Tuy nhiên,' onto previous sentence tail
        long_date = preprocess_script_for_tts(
            "Manchester City trở thành tâm điểm chấn động nhất bóng đá Anh khi giải Ngoại hạng Anh công bố toàn văn phán quyết 958 trang kèm 37 phụ lục ngày 6 tháng 12, qua đó phơi bày chi tiết.",
            language="vi",
        )
        date_chunks = chunk_text_punctuation(long_date, chunk_len=185, min_chunk_len=24)
        for ch in date_chunks:
            self.assertFalse(ch.rstrip().endswith("tháng"), f"Chunk split dangling 'tháng': {ch}")

        connector_para = (
            "Với Manchester United, báo Bồ Đào Nha A Bola khẳng định hậu vệ trái Maxi Araujo chắc chắn rời Sporting tháng một, "
            "mở cơ hội cho Pochettino bên cạnh các mục tiêu Calvin Bassey, Jarrad Branthwaite và Illia Zabarnyi. "
            "Tuy nhiên, Quỷ đỏ cũng lo giữ đội trưởng Bruno Fernandes khi truyền thông Italy liên tục gắn anh với AC Milan."
        )
        conn_chunks = chunk_text_punctuation(connector_para, chunk_len=185, min_chunk_len=24)
        for ch in conn_chunks:
            self.assertFalse(ch.rstrip().endswith("Tuy nhiên,"), f"Connector glued to previous sentence: {ch}")

        # 3. Tight Vietnamese duration budget (short sentence should NOT be bloated by >10%)
        est = RuleDurationEstimator()
        ref = "Sáng nay vừa ra khỏi nhà, tôi đã gặp một chuyện dở khóc dở cười, tưởng chỉ mất 5 phút, ai ngờ cả buổi sáng của tôi đảo lộn hết."
        ref_dur = 196 / 25.0
        short_sent = "Và đây là Bản tin bóng đá sáng ngày bảy tháng mười hai."
        raw_dur = est.calculate_total_weight(short_sent) / (est.calculate_total_weight(ref) / ref_dur)
        pat_dur = est.estimate_duration(short_sent, ref, ref_dur)
        self.assertLess((pat_dur - raw_dur) / raw_dur, 0.09)

        # 4. remove_silence compresses a 600ms internal gap to ~180ms (never doubles to 420ms)
        sr = 24000
        tone = (0.3 * np.sin(2 * np.pi * 440 * np.arange(int(0.5 * sr)) / sr)).astype(np.float32)
        gap = np.zeros(int(0.6 * sr), dtype=np.float32)
        sig = np.concatenate([tone, gap, tone])[np.newaxis, :]
        cleaned = remove_silence(sig, sr, mid_sil=380, lead_sil=70, trail_sil=150)
        cleaned_dur = cleaned.shape[-1] / sr
        self.assertLess(cleaned_dur, 1.30)
        self.assertGreater(cleaned_dur, 1.05)

    def test_vietnamese_decimals_years_and_decimal_safe_chunking(self):
        from omnivoice.utils.text import chunk_text_punctuation

        sample = (
            "Chelsea kiểm soát bóng tới 72,7% với chỉ số bàn thắng kỳ vọng 1,76 so với 1,27 ở phút 84, "
            "nhưng PSG lập kỷ lục 3,8 tỷ đô la Mỹ trong mùa giải 2026-2027 sau vụ 114 cáo buộc giai đoạn 2009 đến 2018 "
            "của Quả bóng vàng 2025 giá 48 triệu bảng với 243 trận thắng."
        )
        processed = preprocess_script_for_tts(sample, language="Auto")
        self.assertIn("bảy mươi hai phẩy bảy phần trăm", processed)
        self.assertIn("một phẩy bảy mươi sáu so với một phẩy hai mươi bảy ở phút tám mươi tư", processed)
        self.assertIn("ba phẩy tám tỷ đô la Mỹ", processed)
        self.assertIn("hai nghìn không trăm hai mươi sáu đến hai nghìn không trăm hai mươi bảy", processed)
        self.assertIn("một trăm mười bốn cáo buộc giai đoạn hai nghìn không trăm linh chín đến hai nghìn không trăm mười tám", processed)
        self.assertIn("Quả bóng vàng hai nghìn không trăm hai mươi lăm giá bốn mươi tám triệu bảng với hai trăm bốn mươi ba trận", processed)

        # Đảm bảo chunk_text_punctuation KHÔNG cắt nát dấu phẩy thập phân kể cả khi tắt Preprocess
        raw_long = (
            "Sức ép khủng khiếp được phản ánh rõ qua thống kê khi Chelsea kiểm soát bóng tới 72,7% trong hiệp một "
            "và đẩy chỉ số bàn thắng kỳ vọng cả trận lên mức 1,76 so với 1,27 của đội khách ở trận cầu đinh vòng cuối."
        )
        chunks = chunk_text_punctuation(raw_long, chunk_len=110, min_chunk_len=24)
        joined = " ".join(chunks)
        self.assertIn("72,7%", joined)
        self.assertIn("1,76", joined)
        self.assertIn("1,27", joined)

    def test_breath_chunking_and_digit_duration_weighting(self):
        from omnivoice.utils.text import chunk_text_punctuation
        from omnivoice.utils.duration import RuleDurationEstimator

        # Đoạn có câu rất dài >185 ký tự (chứa năm 2025) + câu chốt ngắn <85 ký tự
        para = (
            "Trong trận chung kết ngày 1 tháng 12 tại sân Bà Rịa, Chương Thị Kiều chỉ huy hàng thủ nữ "
            "Thành phố Hồ Chí Minh khóa chặt Quả bóng vàng 2025 Nguyễn Thị Bích Thùy, cầm hòa Thái Nguyên "
            "không đều suốt 90 phút trước khi thắng bốn hai ở loạt luân lưu để đoạt Huy chương Vàng. "
            "Sự trở lại của Chương Thị Kiều là điểm tựa quý giá cho bóng đá nữ nước nhà."
        )
        chunks = chunk_text_punctuation(para, chunk_len=185, min_chunk_len=24)
        self.assertTrue(len(chunks) >= 2)
        for ch in chunks:
            self.assertLessEqual(len(ch), 215, f"Chunk quá dài dễ gây rè/vỡ alignment: {len(ch)} chars")

        est = RuleDurationEstimator()
        ref = "Sáng nay vừa ra khỏi nhà, tôi đã gặp một chuyện dở khóc dở cười."
        dur_no_year = est.estimate_duration("Khóa chặt Quả bóng vàng Nguyễn Thị Bích Thùy.", ref, 4.5)
        dur_with_year = est.estimate_duration("Khóa chặt Quả bóng vàng 2025 Nguyễn Thị Bích Thùy.", ref, 4.5)
        # 2025 phải cộng thêm đủ thời lượng cho 'hai nghìn không trăm hai mươi lăm' (> 1.4s)
        self.assertGreater(dur_with_year - dur_no_year, 1.35)

    def test_non_vietnamese_scripts_preserve_original_words(self):
        # 1. English script with Language=Auto (even with accented names like Luis Suárez / Kylian Mbappé)
        en_script = (
            "Welcome to Champions League news! Manchester United drew 2-2 against Sporting CP as Luis Suárez scored twice. "
            "Liverpool beat Club Brugge 3-0 at the World Cup [laugh]."
        )
        en_processed = preprocess_script_for_tts(en_script, language="Auto")
        self.assertIn("Manchester United drew 2-2 against Sporting CP", en_processed)
        self.assertIn("Luis Suárez scored twice", en_processed)
        self.assertIn("Liverpool beat Club Brugge 3-0 at the World Cup [laughter].", en_processed)
        self.assertNotIn("Man chét tơ", en_processed)
        self.assertNotIn("hai hai", en_processed)

        # 2. Explicit English language setting even if text contains numbers/loanwords
        explicit_en = preprocess_script_for_tts("Manchester United 3-0 Liverpool", language="English")
        self.assertEqual(explicit_en, "Manchester United 3-0 Liverpool")


if __name__ == "__main__":
    unittest.main()
