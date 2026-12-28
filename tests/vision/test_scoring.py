"""Regression tests for OCR metrics. No model, GPU or captured images required."""
import json
from pathlib import Path
import unittest

from score_vision_ocr import grade


class TranscriptionScores(unittest.TestCase):
    def test_missing_field_does_not_shift_reference(self):
        result = grade(['01', '02', '03'], '01 03', 'fields')
        self.assertEqual(result['exact'], 1)
        self.assertEqual(result['unordered'], 2)
        self.assertEqual(result['edits'], 2)
        self.assertFalse(result['page'])

    def test_multiword_label_is_one_field(self):
        result = grade(['Bassa Vah', 'Adlam'], 'Bassa   Vah\n\nAdlam', 'lines')
        self.assertEqual(result['exact'], 2)
        self.assertEqual(result['cer'], 0)
        self.assertTrue(result['page'])

    def test_extra_output_counts_even_when_all_requested_items_match(self):
        result = grade(['A'], 'A\nBC', 'lines')
        self.assertEqual(result['exact'], 1)
        self.assertEqual(result['outputs'], 2)
        self.assertEqual(result['cer'], 2)
        self.assertFalse(result['page'])

    def test_abstention_is_a_separate_line_in_blind_mode_only(self):
        answer = 'NONE\nNONE FOUND'
        ref = ['NONE FOUND']
        self.assertTrue(grade(ref, answer, 'lines', blind=True)['page'])
        self.assertFalse(grade(ref, answer, 'lines')['page'])
        self.assertEqual(grade(['1'], 'NONE', 'fields', blind=True)['cer'], 1)

    def test_capture_manifest(self):
        cases = json.loads(Path(__file__).with_name('counted.json').read_text(encoding='utf8'))
        self.assertEqual(len(cases), 6)
        self.assertEqual(len({case['id'] for case in cases}), 6)
        self.assertEqual(sum(len(case['expected']) for case in cases), 48)
        for case in cases:
            with self.subTest(case=case['id']):
                self.assertEqual(case['group'], 'blind')
                self.assertIsNone(case.get('point'))
                self.assertIn('NONE', case['question'])
                self.assertEqual(case['size'], [3840, 2160])
                self.assertRegex(case['sha256'], r'^[0-9a-f]{64}$')
                self.assertEqual(list(case['requested_shape'].values()), [len(case['expected'])])
                text = '\n'.join(case['expected'])
                self.assertTrue(grade(case['expected'], text, case['fmt'], blind=True)['page'])
