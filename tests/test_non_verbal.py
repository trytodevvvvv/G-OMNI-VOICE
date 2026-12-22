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
        self.assertIn("Enzo Maresca đòi Pro Ref phát băng ghi âm va trận hòa Arsenal hai đều", processed)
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
        self.assertIn("sơ đồ bốn-hai-ba-một trước trận gặp RB Lipezig", processed)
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
        self.assertIn("Darby Bắc London: Gabriel Magalyes giải cứu Arsenal hòa Tottenham một đều tại sân Gtech.", processed)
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
        self.assertIn("hai nghìn không trăm hai mươi sáu, hai nghìn không trăm hai mươi bảy", processed)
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

    def test_v13_var_to_va_ai_disambiguation_endash_scores_and_initial_vn_diacritics(self):
        # 1. Capitalized Vietnamese sentence-initial words MUST keep all Vietnamese diacritics (no 'Khong'/'Gianh'/'Chinh'/'Nguyen')
        s_vi_caps = (
            "Không ai ngờ tập thể này lại thắng. Giành cú ăn ba lịch sử! "
            "Nguyên nhân là gì? Chính Sneijder cũng bất ngờ. Tháng tư Thành Hoàng Phòng."
        )
        out_caps = preprocess_script_for_tts(s_vi_caps, language="Auto")
        for kept in ("Không ai ngờ", "Giành cú ăn ba", "Nguyên nhân", "Chính Sneijder", "Tháng tư", "Thành", "Hoàng", "Phòng"):
            self.assertIn(kept, out_caps)
        for bad in ("Khong ", "Gianh ", "Nguyen ", "Chinh ", "Thang "):
            self.assertNotIn(bad, out_caps)

        # 2. VAR / var -> Vietnamese 'va' (while Vardy / Alvaro remain intact)
        s_var = "Trọng tài kiểm tra VAR rất kỹ, công nghệ var từ chối bàn thắng của Jamie Vardy và Alvaro."
        out_var = preprocess_script_for_tts(s_var, language="Auto")
        self.assertIn("kiểm tra va rất kỹ", out_var)
        self.assertIn("công nghệ va từ chối", out_var)
        self.assertIn("Jamie Vardy", out_var)
        self.assertIn("Alvaro", out_var)
        self.assertNotIn("VAR", out_var)

        # 3. Smart AI vs Vietnamese pronoun 'ai'
        self.assertIn("Không ai ngờ", preprocess_script_for_tts("Không ai ngờ điều này.", language="Auto"))
        self.assertIn("ai xứng đáng", preprocess_script_for_tts("Còn bạn, ai xứng đáng hơn?", language="Auto"))
        self.assertIn("Ai cũng biết", preprocess_script_for_tts("Ai cũng biết Messi giỏi.", language="Auto"))
        self.assertIn("KHÔNG ai NGỜ", preprocess_script_for_tts("KHÔNG AI NGỜ U23 VIỆT NAM VÀO CHUNG KẾT", language="Auto"))
        self.assertIn("trí tuệ nhân tạo ây ai", preprocess_script_for_tts("Công nghệ trí tuệ nhân tạo AI đang bùng nổ.", language="Auto"))
        self.assertIn("CÔNG NGHỆ ây ai", preprocess_script_for_tts("CÔNG NGHỆ AI THAY ĐỔI BÓNG ĐÁ", language="Auto"))
        self.assertIn("Ây ai đã dự đoán", preprocess_script_for_tts("AI đã dự đoán đội vô địch.", language="Auto"))
        self.assertIn("Hệ thống ây ai và va", preprocess_script_for_tts("Hệ thống AI và VAR hỗ trợ trọng tài.", language="Auto"))

        # 4. En-dash scorelines (1–2, 2–2, 4–3, 1–1) normalize cleanly without leftover '–'
        s_dash = "Đội thua sát nút 1–2, sau đó hòa Qatar 2–2, thắng luân lưu 4–3 và gỡ hòa 1–1."
        out_dash = preprocess_script_for_tts(s_dash, language="Auto")
        self.assertIn("thua sát nút một hai", out_dash)
        self.assertIn("hòa Qatar hai đều", out_dash)
        self.assertIn("thắng luân lưu bốn ba", out_dash)
        self.assertIn("gỡ hòa một đều", out_dash)
        self.assertNotIn("–", out_dash)

    def test_v14_season_ranges_dot_decimals_emdash_vn_sentences_and_atomic_numbers(self):
        from omnivoice.utils.text import _split_into_sentences, chunk_text_punctuation

        # 1. Consecutive season ranges avoid triple 'đến', while multi-year spans keep 'đến'
        s_seasons = (
            "Trước đó, Ủy ban độc lập kết luận đội chủ sân Etihad vi phạm xuyên suốt chín mùa giải "
            "từ 2009-2010 đến 2017-2018, còn giai đoạn 2027-2030 sẽ áp dụng luật mới từ đầu mùa 2026-2027 đến nay."
        )
        out_seasons = preprocess_script_for_tts(s_seasons, language="Auto")
        self.assertIn(
            "từ hai nghìn không trăm linh chín, hai nghìn không trăm mười đến hai nghìn không trăm mười bảy, hai nghìn không trăm mười tám",
            out_seasons,
        )
        self.assertIn("giai đoạn hai nghìn không trăm hai mươi bảy đến hai nghìn không trăm ba mươi", out_seasons)
        self.assertIn("từ đầu mùa hai nghìn không trăm hai mươi sáu, hai nghìn không trăm hai mươi bảy đến nay", out_seasons)
        self.assertNotIn("mười đến hai nghìn không trăm mười bảy đến", out_seasons)

        # 2. Dot version/decimal ('Forward 4.0') vs thousands ('1.000')
        s_ver = "Khoản tiền 1.000 tỷ từ chương trình Forward 4.0 và Web 3.5."
        out_ver = preprocess_script_for_tts(s_ver, language="Auto")
        self.assertIn("một nghìn tỷ", out_ver)
        self.assertIn("Forward bốn chấm không", out_ver)
        self.assertIn("Web ba chấm năm", out_ver)

        # 3. Sentence-initial numbers are capitalized & em-dash becomes smooth comma pause without glued text
        s_dash_cap = "90 năm sau mùa giải 1936-1937, Martin Palermo — tác giả 236 bàn — bước lên chấm 11 mét."
        out_dc = preprocess_script_for_tts(s_dash_cap, language="Auto")
        self.assertTrue(out_dc.startswith("Chín mươi năm sau mùa giải một nghìn chín trăm ba mươi sáu, một nghìn chín trăm ba mươi bảy"))
        self.assertIn("Martin Palermo, tác giả hai trăm ba mươi sáu bàn, bước lên", out_dc)
        self.assertNotIn("—", out_dc)

        # 4. Vietnamese single-letter sentence endings ('Đông Nam Á.', 'nước Ý.', 'Serie A.') MUST split properly
        #    while English middle initials ('John F. Kennedy') stay intact
        s_vn_end = (
            "Đội tuyển bảo vệ ngôi vô địch Đông Nam Á. Chính phong độ ổn định giúp anh tỏa sáng. "
            "Cầu thủ rời nước Ý. Sau đó anh vô địch Serie A. Huyền thoại John F. Kennedy từng phát biểu."
        )
        sents = _split_into_sentences(s_vn_end)
        self.assertEqual(len(sents), 5, f"Expected 5 sentences, got {len(sents)}: {sents}")
        self.assertTrue(sents[0].endswith("Đông Nam Á."))
        self.assertTrue(sents[1].startswith("Chính phong độ"))
        self.assertTrue(sents[2].endswith("nước Ý."))
        self.assertTrue(sents[3].endswith("Serie A."))
        self.assertIn("John F. Kennedy", sents[4])

        # 5. Oversized clause chunker NEVER chops inside a Vietnamese multi-word number/year chain
        huge_num_clause = (
            "Ủy ban độc lập kết luận đội chủ sân Etihad vi phạm nghiêm trọng các quy định tài chính xuyên suốt chín mùa giải "
            "từ hai nghìn không trăm linh chín đến hai nghìn không trăm mười đến hai nghìn không trăm mười bảy đến hai nghìn không trăm mười tám"
        )
        chunks = chunk_text_punctuation(huge_num_clause, chunk_len=190, min_chunk_len=22)
        self.assertGreaterEqual(len(chunks), 2)
        for ch in chunks[:-1]:
            self.assertFalse(ch.rstrip().endswith(("không", "nghìn", "trăm", "mười", "đến", "từ")), f"Split inside number: {ch}")
        self.assertFalse(chunks[1].lstrip().startswith(("trăm", "nghìn", "mươi", "linh")), f"Next chunk starts mid-number: {chunks[1]}")

        # 6. Tottenham stays natural English (not 'Tottnum' which sounds like 'Tốt Nồm')
        out_tot = preprocess_script_for_tts("Cổ động viên Tottenham Hotspur và Tottenham rất bức xúc.", language="Auto")
        self.assertIn("Tottenham Hotspur", out_tot)
        self.assertIn("Tottenham", out_tot)
        self.assertNotIn("Tottnum", out_tot)


if __name__ == "__main__":
    unittest.main()
