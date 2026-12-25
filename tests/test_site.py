"""The results site must say what the records say (offline)."""
import os
import re
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "site"))
import build_data  # noqa: E402

WORDS = ("Zero One Two Three Four Five Six Seven Eight Nine Ten Eleven Twelve Thirteen Fourteen "
         "Fifteen").split()


class TestSite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = build_data.read(ROOT, "site", "index.html")
        cls.data = build_data.build()

    def test_data_js_is_current(self):
        self.assertEqual(build_data.read(build_data.OUT), build_data.render(),
                         "run `python site/build_data.py`")

    def test_every_marked_number_matches_the_records(self):
        marked = re.findall(r'data-n="(\w+)"[^>]*>([^<]*)<', self.html)
        self.assertEqual(len(marked), self.html.count("data-n="))
        for key, shown in marked:
            self.assertEqual(shown, self.data["facts"][key], key)

    def test_headlines_match_the_records(self):
        facts = self.data["facts"]
        self.assertEqual(facts["approved"], "0", "a patch was approved: rewrite the site's headline")
        self.assertIn(f"{WORDS[int(facts['crit_pass'])]} of {WORDS[int(facts['crit_all'])].lower()} criteria pass",
                      self.html)

    def test_every_patch_has_its_cloth(self):
        for p in self.data["patches"]:
            self.assertTrue(os.path.exists(os.path.join(ROOT, "site", "img", p["id"] + ".webp")), p["id"])


if __name__ == "__main__":
    unittest.main()
