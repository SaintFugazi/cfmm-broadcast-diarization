"""Offline tests for the search-term matcher (utils/keywords.py).

    python -m unittest discover -s tests -v
"""
import os
import unittest

from utils.keywords import KeywordMatcher, load_matcher, parse_terms, summarise

QUERY = ('"Islam" OR "Muslim" OR  "Muslims" OR "Qur\'an" OR "Shari’a" OR "Shia" OR "Shia\'s" '
         'OR "Prophet Muhammad" OR "Eid" OR "Muslim" OR "Allah hu Akbar"??')


class ParseTest(unittest.TestCase):
    def test_reads_quoted_terms_and_ignores_the_rest(self):
        terms = parse_terms(QUERY)
        self.assertEqual(terms[:3], ["Islam", "Muslim", "Muslims"])
        self.assertEqual(terms.count("Muslim"), 1)               # duplicate dropped
        self.assertIn("Shari'a", terms)                           # curly apostrophe normalised
        self.assertEqual(terms[-1], "Allah hu Akbar")             # trailing junk ignored

    def test_the_shipped_list_loads(self):
        m = load_matcher()
        self.assertIsNotNone(m, "config/muslim_filters.txt is missing")
        self.assertGreater(len(m.terms), 50)
        self.assertEqual(len(m.sha256), 64)


class MatchTest(unittest.TestCase):
    def setUp(self):
        self.m = KeywordMatcher(parse_terms(QUERY))

    def test_case_insensitive_whole_words(self):
        hits = self.m.count("MUSLIM leaders and muslims. Islamabad is not Islam.")
        self.assertEqual(hits, {"Muslim": 1, "Muslims": 1, "Islam": 1})

    def test_short_terms_do_not_match_inside_other_words(self):
        self.assertEqual(self.m.count("Reid said the eider duck had a Shiatsu"), {})
        self.assertEqual(self.m.count("Eid celebrations"), {"Eid": 1})

    def test_apostrophes_and_whitespace_variants(self):
        self.assertEqual(self.m.count("the Qur’an and the Qur'an"), {"Qur'an": 2})
        self.assertEqual(self.m.count("the Prophet\\nMuhammad"), {})       # literal backslash-n
        self.assertEqual(self.m.count("the Prophet   Muhammad"), {"Prophet Muhammad": 1})
        self.assertEqual(self.m.count("Allah hu Akbar"), {"Allah hu Akbar": 1})

    def test_longest_term_wins_at_a_position(self):
        self.assertEqual(self.m.count("the Shia's view and the Shia view"),
                         {"Shia's": 1, "Shia": 1})

    def test_empty_text_and_empty_list(self):
        self.assertEqual(self.m.count(None), {})
        self.assertEqual(KeywordMatcher([]).count("Muslim"), {})

    def test_describe_and_summarise(self):
        a = self.m.count("Muslim Muslim Islam")
        self.assertEqual(KeywordMatcher.describe(a), "Muslim (2), Islam")
        s = summarise([a, self.m.count("nothing"), self.m.count("Eid")])
        self.assertEqual(s, {"hits": 4, "turns": 2, "terms": "Muslim (2), Eid, Islam"})


class ConfigTest(unittest.TestCase):
    def test_env_points_at_another_list(self):
        import tempfile
        from utils import keywords
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
            f.write('"Mosque" OR "Imam"')
        try:
            os.environ["DIARIZATION_KEYWORDS_FILE"] = f.name
            self.assertEqual(keywords.load_matcher().terms, ["Mosque", "Imam"])
        finally:
            os.environ.pop("DIARIZATION_KEYWORDS_FILE", None)
            os.unlink(f.name)


if __name__ == "__main__":
    unittest.main()
