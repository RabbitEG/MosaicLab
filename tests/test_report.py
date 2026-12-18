import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from mosaiclab.report import render_report

BROWSER = (
    shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
)


def make_results():
    return {
        "name": "样本 </script><script>alert(1)</script>",
        "mode": "point",
        "grid": {"step": 13, "origin": [3, 5]},
        "charset_size": 10,
        "lines": [
            {
                "id": "test",
                "box": [1, 2, 90, 30],
                "slots": [
                    {"chars": "我你", "errors": [0, 2]},
                    {"chars": "好", "errors": [1]},
                ],
                "limit": 5,
                "top": [{"text": "你好", "score": -1}],
                "preview": None,
            },
            {
                "id": "empty",
                "box": [1, 35, 90, 60],
                "slots": [{"chars": "", "errors": []}],
                "limit": 5,
                "top": [],
                "preview": None,
            },
        ],
    }


class ReportTest(unittest.TestCase):
    def test_single_file_escapes_script_and_omits_truth(self):
        html = render_report(make_results())
        self.assertNotIn("样本 </script><script>alert(1)</script>", html)
        self.assertIn(r"样本 \u003c/script>", html)
        self.assertNotIn('"truth":', html)
        self.assertNotIn("/*__REPORT_DATA__*/", html)
        self.assertNotIn("<script src=", html)

    def test_truth_is_only_embedded_when_supplied(self):
        html = render_report(make_results(), {"test": "我好"})
        self.assertIn('"truth":{"test":"我好"}', html)
        self.assertNotIn('"truth":', render_report(make_results()))

    def test_bad_slot_is_rejected(self):
        case = make_results()
        case["lines"][0]["slots"][0]["errors"] = [5]
        with self.assertRaises(ValueError):
            render_report(case)

    def test_unsorted_scores_rejected(self):
        case = make_results()
        case["lines"][0]["slots"][0]["errors"] = [4, 3]
        with self.assertRaises(ValueError):
            render_report(case)

    def test_blank_line_collection(self):
        case = make_results()
        case["lines"] = []
        self.assertIn('"lines":[]', render_report(case))

    @unittest.skipUnless(BROWSER, "Chrome or Chromium unavailable")
    def test_browser_interactions(self):
        html = render_report(make_results(), {"test": "我好"})
        test = """<script>
        let ok = document.querySelectorAll('#slots button').length === 2;
        ok &&= document.getElementById('combination').textContent.includes('2 种组合');
        document.getElementById('reveal').click();
        ok &&= document.getElementById('truth-note').textContent.includes('我好');
        const input = document.getElementById('check-input');
        input.value = '你好'; input.dispatchEvent(new Event('input'));
        ok &&= document.getElementById('feedback').className === 'good';
        input.value = '您好'; input.dispatchEvent(new Event('input'));
        ok &&= document.getElementById('feedback').className === 'bad';
        const select = document.getElementById('line');
        select.value = '1'; select.dispatchEvent(new Event('change'));
        ok &&= document.getElementById('combination').textContent.includes('0 种组合');
        ok &&= document.getElementById('truth-control').hidden;
        document.body.textContent = ok ? 'REPORT_TEST_PASS' : 'REPORT_TEST_FAIL';
        </script>"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.html"
            path.write_text(html.replace("</body>", test + "</body>"), encoding="utf-8")
            result = subprocess.run(
                [
                    BROWSER,
                    "--headless",
                    "--no-first-run",
                    "--disable-background-networking",
                    "--no-sandbox",
                    "--disable-gpu",
                    "--disable-dev-shm-usage",
                    f"--user-data-dir={tmp}/profile",
                    "--dump-dom",
                    path.as_uri(),
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=True,
            )
            self.assertIn("REPORT_TEST_PASS", result.stdout)
            self.assertNotIn("REPORT_TEST_FAIL", result.stdout)


if __name__ == "__main__":
    unittest.main()
