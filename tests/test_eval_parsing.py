import unittest

from pravida_eval.parsing import parse_conservative, parse_exploratory, parse_strict

MEDQA = [
    # text, strict, conservative, exploratory
    ("ANSWER: B", "B", "B", "B"),
    ("ANSWER: B.", "B", "B", "B"),
    ("Reasoning line\nANSWER: A", "A", "A", "A"),
    ("**ANSWER: C**", None, "C", "C"),
    ("The answer is (D).", None, "D", "D"),
    ("B", None, "B", "B"),
    ("(B)", None, "B", "B"),
    ("answer: b", None, None, None),
    ("The answer is a 45-year-old man.\nANSWER: C", "C", "C", "C"),
    ("Answer: A ... final answer: B", None, None, None),
    ("ANSWER: A\nANSWER: B", None, None, None),
    ("<think>maybe A</think>\nANSWER: C", "C", "C", "C"),
    ("I would pick B here", None, None, "B"),
    ("", None, None, None),
    (None, None, None, None),
]
PUBMED = [
    ("ANSWER: yes", "yes", "yes", "yes"),
    ("ANSWER: Maybe", "maybe", "maybe", "maybe"),
    ("No", None, "no", "no"),
    ("Answer: no. Final answer: yes", None, None, None),
    ("The evidence suggests yes", None, None, "yes"),
    ("yes or no? Unclear", None, None, None),
]


class ParserTests(unittest.TestCase):
    def check(self, cases, bench):
        for text, s, c, e in cases:
            with self.subTest(text=text):
                self.assertEqual(parse_strict(text, bench).label, s)
                self.assertEqual(parse_conservative(text, bench).label, c)
                self.assertEqual(parse_exploratory(text, bench).label, e)

    def test_medqa(self):
        self.check(MEDQA, "medqa")

    def test_pubmedqa(self):
        self.check(PUBMED, "pubmedqa")

    def test_option_text_exploratory_only(self):
        opts = {"A": "Aspirin", "B": "Heparin", "C": "Warfarin", "D": "Alteplase"}
        self.assertIsNone(parse_conservative("Start heparin now.", "medqa").label)
        self.assertEqual(parse_exploratory("Start heparin now.", "medqa", opts).label, "B")
        r = parse_exploratory("heparin or warfarin", "medqa", opts)
        self.assertIsNone(r.label)
        self.assertEqual(r.status, "ambiguous")

    def test_status_codes(self):
        self.assertEqual(parse_strict("", "medqa").status, "empty")
        self.assertEqual(parse_conservative("Answer: A, answer: B", "medqa").status, "ambiguous")
        self.assertEqual(parse_conservative("no idea", "medqa").status, "no_match")


if __name__ == "__main__":
    unittest.main()
