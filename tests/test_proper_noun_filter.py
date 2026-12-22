import unittest
from omnivoice.utils.proper_noun_filter import (
    apply_smart_proper_noun_filter,
    normalize_oov_european_token,
    detect_embedded_foreign_terms,
    classify_segment_language,
    resolve_smart_tts_language,
)
from omnivoice.utils.non_verbal import preprocess_script_for_tts


class TestProperNounFilterAndRouter(unittest.TestCase):
    def test_english_clubs_players_stadiums_preserved_100_percent(self):
        sample = (
            "Arsenal hòa Tottenham 1-1 trong trận Derby Bắc London tại sân Gtech, "
            "còn Manchester United, Liverpool, Chelsea và Aston Villa đều hướng tới Champions League. "
            "School và Schedule không bị đổi."
        )
        out = apply_smart_proper_noun_filter(sample)
        for kept in (
            "Arsenal", "Tottenham", "Gtech",
            "Manchester United", "Liverpool", "Chelsea",
            "Aston Villa", "Champions League", "School", "Schedule",
        ):
            self.assertIn(kept, out)
        # Irregular UK spelling Derby -> Darby; Tottenham kept natural English (v14)
        self.assertNotIn("Tottnum", out)
        self.assertIn("Darby", out)

    def test_curated_european_non_english_respelling(self):
        sample = (
            "Florian Wirtz, Joshua Kimmich, Manuel Neuer và Thomas Tuchel đối đầu "
            "Marseille, Aurélien Tchouaméni, Maxence Lacroix, Didier Deschamps, "
            "Lecce, Bologna, Carlo Ancelotti, Sevilla, Xabi Alonso, Villarreal, "
            "Raphinha, Gabriel Magalhães, Dominik Szoboszlai, Wojciech Szczęsny, "
            "Kevin De Bruyne, Virgil van Dijk, Luka Modrić và Leicester City."
        )
        out = apply_smart_proper_noun_filter(sample)
        expected_pairs = [
            "Florian Virts",
            "Joshua Kimmik",
            "Manuel Noyer",
            "Thomas Tookhel",
            "Marsay",
            "Aurelien Chuameni",
            "Maxence Lacroa",
            "Didier Dayshom",
            "Lechay",
            "Bolonya",
            "Carlo Anchelotti",
            "Seviya",
            "Shabi Alonso",
            "Viyareal",
            "Rafinya",
            "Gabriel Magalyes",
            "Dominik Soboslai",
            "Voychek Shesny",
            "Kevin De Broyna",
            "Virgil van Dike",
            "Luka Modrich",
            "Lester City",
        ]
        for exp in expected_pairs:
            self.assertIn(exp, out)

    def test_dynamic_oov_european_rules_and_vietnamese_safety(self):
        self.assertEqual(normalize_oov_european_token("Peña"), "Penya")
        self.assertEqual(normalize_oov_european_token("Paulinho"), "Paulinyo")
        self.assertEqual(normalize_oov_european_token("Rakitić"), "Rakitich")
        self.assertEqual(normalize_oov_european_token("Schmitz"), "Shmits")
        self.assertEqual(normalize_oov_european_token("Gonçalo"), "Gonsalo")
        self.assertEqual(normalize_oov_european_token("School"), "School")
        self.assertEqual(normalize_oov_european_token("Schedule"), "Schedule")
        # Tuyệt đối không chạm từ tiếng Việt có dấu đặc thù hoặc từ đơn âm tiết viết hoa đầu câu
        for vi_word in (
            "Nguyễn", "Trần", "Quảng", "chiến", "phán", "đội", "trận",
            "Không", "Giành", "Nguyên", "Chính", "Tháng", "Thành", "Hoàng", "Phòng",
        ):
            self.assertEqual(normalize_oov_european_token(vi_word), vi_word)
        # Câu thuần Việt chứa 'va' / 'ai' giữ vi_pure -> language='Vietnamese'
        vi_va_ai = "Không ai ngờ trọng tài kiểm tra va rất kỹ ở phút cuối."
        self.assertEqual(classify_segment_language(vi_va_ai)[0], "vi_pure")
        self.assertEqual(resolve_smart_tts_language(vi_va_ai, "Auto"), "Vietnamese")

    def test_custom_lexicon_and_inline_override_win_over_auto_filter(self):
        custom = {
            "Marseille": "Mác-xây",
            "Schalke 04": "Schalke không bốn",
        }
        sample = "Trận {Wirtz|Wirtz} gặp Marseille và Schalke 04 [pause:0.5s] quá hấp dẫn."
        filtered = apply_smart_proper_noun_filter(sample, custom_lexicon=custom)
        # Cả cụm đa từ "Schalke 04", từ đơn "Marseille", inline "{Wirtz|Wirtz}" và tag "[pause:0.5s]" đều được bảo vệ
        self.assertIn("{Wirtz|Wirtz}", filtered)
        self.assertIn("Marseille", filtered)
        self.assertIn("Schalke 04", filtered)
        self.assertIn("[pause:0.5s]", filtered)

        full = preprocess_script_for_tts(sample, lexicon=custom, language="Auto")
        self.assertIn("Trận Wirtz gặp Mác-xây và Schalke không bốn [pause:0.5s]", full)

    def test_segment_language_classification_and_smart_routing(self):
        # 1. Thuần Việt -> vi_pure -> "Vietnamese"
        vi_only = "Đội tuyển Việt Nam có phong độ rất ổn định trong trận mở màn."
        self.assertEqual(classify_segment_language(vi_only)[0], "vi_pure")
        self.assertEqual(resolve_smart_tts_language(vi_only, "Auto"), "Vietnamese")

        # 2. Việt trộn tên CLB/cầu thủ Anh & châu Âu -> vi_en_mixed -> None (song ngữ mượt)
        for mixed in (
            "Chelsea đánh bại Liverpool ba không tại sân Stamford Bridge.",
            "Arsenal hòa Tottenham một đều ở trận Derby Bắc London.",
            "Barcelona thắng đậm nhờ Bukayo Saka và Florian Virts.",
        ):
            self.assertEqual(classify_segment_language(mixed)[0], "vi_en_mixed", f"Failed on: {mixed}")
            self.assertIsNone(resolve_smart_tts_language(mixed, "Auto"), f"Expected None on: {mixed}")
            self.assertTrue(len(detect_embedded_foreign_terms(mixed)) >= 1)

        # 3. Thuần Anh (kể cả có tên mang dấu Latin như Luis Suárez / Kylian Mbappé) -> en_pure -> "English"
        en_only = "Welcome to Champions League news! Luis Suárez and Kylian Mbappé scored twice."
        self.assertEqual(classify_segment_language(en_only)[0], "en_pure")
        self.assertEqual(resolve_smart_tts_language(en_only, "Auto"), "English")

        # 4. Lựa chọn tường minh của người dùng luôn được tôn trọng 100%
        self.assertEqual(resolve_smart_tts_language(mixed, "Vietnamese"), "Vietnamese")
        self.assertEqual(resolve_smart_tts_language(vi_only, "English"), "English")

    def test_mixed_multiline_script_preserves_pure_english_lines(self):
        script = (
            "Liverpool beat Arsenal 3-0 at Anfield!\n"
            "Trong khi đó, Florian Wirtz giúp Bayern thắng 2-1 trước Marseille."
        )
        processed = preprocess_script_for_tts(script, language="Auto")
        lines = processed.split("\n")
        self.assertEqual(lines[0], "Liverpool beat Arsenal 3-0 at Anfield!")
        self.assertIn("Florian Virts giúp Bayern thắng hai một trước Marsay", lines[1])

    def test_accented_foreign_players_and_multisyllable_bilingual_routing(self):
        # 1. Roméo Lavia -> Romeo Lavia AND routed to vi_en_mixed (language=None), not vi_pure!
        s_romeo = preprocess_script_for_tts("Hôm nay Roméo Lavia đá rất hay.", language="Auto")
        self.assertIn("Romeo Lavia", s_romeo)
        self.assertNotIn("Roméo", s_romeo)
        seg, foreign = classify_segment_language(s_romeo)
        self.assertEqual(seg, "vi_en_mixed")
        self.assertIsNone(resolve_smart_tts_language(s_romeo, "Auto"))
        self.assertIn("Romeo", foreign)
        self.assertIn("Lavia", foreign)

        # 2. Other multisyllabic foreign names without rare consonants (Saka, Nusa, Mbappe, Dembele) -> vi_en_mixed
        for s_name in (
            "Tiền đạo Saka ghi bàn mở tỷ số.",
            "Cầu thủ trẻ Nusa đang lên phong độ.",
            "Ngôi sao Mbappé chuẩn bị đá chính.",
        ):
            out_n = preprocess_script_for_tts(s_name, language="Auto")
            self.assertEqual(classify_segment_language(out_n)[0], "vi_en_mixed", f"Expected mixed for: {out_n}")

        # 3. Short accented & hyphenated foreign names (Théo, Léo, Raúl, Aït-Nouri, João) cleanly stripped
        s_short = (
            "Cầu thủ Théo Hernandez, Léo Ortiz, Raúl Jiménez, Rayan Aït-Nouri và João Pedro cùng ra sân."
        )
        out_short = preprocess_script_for_tts(s_short, language="Auto")
        for expected in ("Theo Hernandez", "Leo Ortiz", "Raul Jimenez", "Rayan Ait-Nouri", "Joao Pedro"):
            self.assertIn(expected, out_short)
        for bad in ("Théo", "Léo", "Raúl", "Aït-Nouri", "João"):
            self.assertNotIn(bad, out_short)

        # 4. Pure Vietnamese sentences (including unaccented VN monosyllables) stay 100% untouched & vi_pure
        vi_pure = "Chiều nay đội tuyển Việt Nam tập chiến thuật trong sân vận động quốc gia."
        self.assertEqual(preprocess_script_for_tts(vi_pure, language="Auto"), vi_pure)
        self.assertEqual(classify_segment_language(vi_pure)[0], "vi_pure")


if __name__ == "__main__":
    unittest.main()
