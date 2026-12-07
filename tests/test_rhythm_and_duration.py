import unittest
from omnivoice.utils.duration import RuleDurationEstimator, calculate_vn_en_syllable_weight
from omnivoice.utils.non_verbal import insert_soft_breath_commas_vi, preprocess_script_for_tts
from omnivoice.utils.text import chunk_text_punctuation


class TestRhythmAndDurationV3(unittest.TestCase):
    def test_syllable_aware_vietnamese_duration_eliminates_char_bloat(self):
        # Cả 2 câu đều đúng 11 âm tiết tiếng Việt, nhưng câu 1 có tổng số chữ cái gấp >2 lần câu 2
        long_spelling = "nghiên cứu chuyển nhượng nghiêm trọng chương trình huấn luyện viên"
        short_spelling = "ba đi ra nhà ăn cơm có cá và gà nữa"
        w_long = calculate_vn_en_syllable_weight(long_spelling)
        w_short = calculate_vn_en_syllable_weight(short_spelling)
        ratio = w_long / w_short
        # Tỉ lệ âm học thực tế chỉ ~1.12–1.20x (cách đếm chữ cái cũ bị đội lên >2.1x gây hụt hơi)
        self.assertLess(ratio, 1.25)
        self.assertGreater(ratio, 1.0)

        est = RuleDurationEstimator()
        ref = "Sáng nay vừa ra khỏi nhà, tôi đã gặp một chuyện dở khóc dở cười."
        dur_long = est.estimate_duration(long_spelling, ref, 4.0)
        dur_short = est.estimate_duration(short_spelling, ref, 4.0)
        self.assertLess(dur_long / dur_short, 1.25)

    def test_english_proper_nouns_and_mixed_ref_use_consistent_syllable_scale(self):
        est = RuleDurationEstimator()
        ref_vi = "Sáng nay vừa ra khỏi nhà, tôi đã gặp một chuyện dở khóc dở cười."
        en_line = "Liverpool beat Arsenal at Stamford Bridge!"
        dur_en = est.estimate_duration(en_line, ref_vi, 4.0)
        # 10 âm tiết tiếng Anh trên nền giọng nói ~4 âm tiết/giây -> khoảng 2.0–3.2 giây
        self.assertGreater(dur_en, 1.8)
        self.assertLess(dur_en, 3.4)

    def test_no_fake_commas_injected_on_normal_vietnamese_clauses(self):
        sentence = (
            "Đội chủ sân Emirates hoàn toàn đủ sức để đánh bại đối thủ ngay khi trọng tài thổi còi bắt đầu trận đấu "
            "sau chuỗi trận ấn tượng vừa qua."
        )
        out = insert_soft_breath_commas_vi(sentence)
        self.assertEqual(out, sentence)
        self.assertNotIn(", để", out)
        self.assertNotIn(", khi", out)
        self.assertNotIn(", sau", out)

        processed = preprocess_script_for_tts(sentence, language="Auto")
        self.assertNotIn(", để", processed)
        self.assertNotIn(", khi", processed)

    def test_single_breath_chunking_keeps_normal_football_sentences_intact(self):
        # Câu bản tin bóng đá 175 ký tự không còn bị chặt đôi như ngưỡng cũ 108 ký tự
        sentence = (
            "Arsenal hòa Tottenham một đều tại sân Gtech trong trận Derby Bắc London đầy kịch tính "
            "khi đội trưởng đội chủ nhà phải rời sân sớm vì chấn thương gân kheo ở hiệp hai."
        )
        chunks = chunk_text_punctuation(sentence, chunk_len=210, min_chunk_len=24)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0], sentence)


if __name__ == "__main__":
    unittest.main()
