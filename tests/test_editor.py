import json
import re
import unittest

from PIL import Image

from mosaiclab.editor import render_editor


class EditorTests(unittest.TestCase):
    def test_embeds_valid_json_and_escapes_script_breakout(self):
        job = {
            "name": "</script><script>throw 123</script>",
            "image": "sample.png",
            "size": 10,
            "mode": "mean",
            "grid": {"step": 4, "origin": [1, 2], "method": "manual"},
            "lines": [{"id": "a", "box": [1, 2, 15, 10], "count": 2, "custom": 3}],
            "custom": {"unknown": ["保留"]},
        }
        html = render_editor(Image.new("RGB", (20, 15), "white"), job)
        self.assertNotIn(job["name"], html)
        match = re.search(r"const job = (.*);\nconst imageData", html)
        self.assertIsNotNone(match)
        self.assertEqual(json.loads(match.group(1)), job)
        self.assertIn("data:image/png;base64,", html)
        self.assertNotIn("/*__MOSAIC_JOB__*/", html)
        self.assertEqual(job["lines"][0]["box"], [1, 2, 15, 10])

    def test_bad_input(self):
        image = Image.new("RGB", (20, 15), "white")
        with self.assertRaises(TypeError):
            render_editor("path", {})
        with self.assertRaises(TypeError):
            render_editor(image, [])
        with self.assertRaises(ValueError):
            render_editor(image, {"grid": []})
        with self.assertRaises(ValueError):
            render_editor(image, {"lines": {}})
        with self.assertRaises(ValueError):
            render_editor(image, {"num": float("nan")})

    def test_default_fields_are_added_without_mutating_input(self):
        job = {"name": "demo"}
        html = render_editor(Image.new("RGB", (20, 15)), job)
        match = re.search(r"const job = (.*);\nconst imageData", html)
        result = json.loads(match.group(1))
        self.assertEqual(job, {"name": "demo"})
        self.assertEqual(result["lines"], [])
        self.assertEqual(result["grid"], {"step": 10, "origin": [0, 0]})


if __name__ == "__main__":
    unittest.main()
