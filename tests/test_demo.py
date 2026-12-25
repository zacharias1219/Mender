"""The offline demo runs the real loop without a key or a call, and every output says it is simulated."""
import contextlib
import io
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import demo  # noqa: E402
import gate  # noqa: E402
import gen_data as gd  # noqa: E402
import groq_client as gc  # noqa: E402
import report  # noqa: E402
import run  # noqa: E402


class DemoTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = tempfile.mkdtemp(prefix="mender-demo-")
        cls.addClassCleanup(shutil.rmtree, root, True)
        shutil.copytree(os.path.join(REPO, "prompts"), os.path.join(root, "prompts"))
        cls.ledger = run.read_ledger()
        env = {k: v for k, v in os.environ.items() if k != "GROQ_API_KEY"}
        with mock.patch.object(gd, "ROOT", root), mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.object(gc, "_post", side_effect=AssertionError("API called")), \
                mock.patch.object(gc, "_write_entry", side_effect=AssertionError("cache written")), \
                mock.patch.object(sys, "argv", ["demo.py"]), contextlib.redirect_stdout(io.StringIO()) as out:
            demo.main()
        cls.out = out.getvalue()
        cls.dir = os.path.join(root, "runs", os.listdir(os.path.join(root, "runs"))[0])
        cls.st, cls.cands = report.load(cls.dir)

    def test_shows_every_reason_code_and_two_approvals(self):
        self.assertEqual({c["reason"] for c in self.cands if c["reason"]}, set(gate.REASONS))
        self.assertEqual([x["version"] for x in self.st["accepted"]], ["v001", "v002"])
        self.assertTrue(all(c["approved"] or c["reason"] for c in self.cands))

    def test_every_output_is_marked_simulated(self):
        self.assertIn("SIMULATED", self.out)
        self.assertTrue(self.dir.endswith("-demo"))
        for name in ("REPORT.md", "report.svg"):
            with open(os.path.join(self.dir, name), encoding="utf-8") as f:
                self.assertIn("SIMULATED", f.read(), name)
        with mock.patch.object(sys, "argv", ["report.py", self.dir, "--criteria"]), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            report.main()
        self.assertTrue(out.getvalue().startswith("SIMULATED"))

    def test_test_split_is_not_scored(self):
        self.assertNotIn("test", self.st)
        self.assertEqual(run.read_ledger(), self.ledger)


if __name__ == "__main__":
    unittest.main()
