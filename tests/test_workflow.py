"""Round-trip checks for the public CLI, with only generated inputs."""

import contextlib
import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import ProxyHandler, build_opener

import numpy as np
from PIL import Image

from mosaiclab.cli import main
from mosaiclab.demo import demo_font
from mosaiclab.evaluate import check_proposals, metrics
from mosaiclab.view import viewer
from mosaiclab.workflow import load_evidence, rank, read_json, write_json


class Workflow(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name)
        try:
            self.font, self.index = demo_font()
        except ValueError:
            self.skipTest("demo font unavailable")

    def invoke(self, *args, code=0):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            ret = main(list(map(str, args)))
        self.assertEqual(ret, code, buf.getvalue())
        return buf.getvalue()

    def test_cli_round_trip(self):
        root = self.base / "case"
        self.invoke("demo", "--out", root)
        source = read_json(root / "job.json")
        labels = read_json(root / "truth.json")
        truth_path = root / "truth.json"
        truth_path.rename(root / "unseen.json")
        letters = self.base / "letters.txt"
        letters.write_text(source["charset"], encoding="utf-8")
        args = []
        for line in source["lines"]:
            args.extend(["--line", *line["box"], line["count"]])
        new = self.base / "new"
        self.invoke(
            "prepare",
            root / "input.png",
            "--out",
            new,
            "--font",
            self.font,
            "--font-index",
            self.index,
            "--charset-file",
            letters,
            *args,
        )
        settings = new / "job.json"
        self.assertEqual(json.loads(self.invoke("grid", settings))["origin"], [3, 5])
        cfg = read_json(settings)
        cfg["shift"] = 0
        left, t, r, b = cfg["lines"][0]["box"]
        cfg["lines"][0]["edges"] = list(range(left, r + 1, 32))
        write_json(settings, cfg)
        out = self.base / "inference"
        self.invoke("run", settings, "--auto-grid", "--out", out)
        self.invoke("run", settings, "--out", out, code=2)
        meta, errs = load_evidence(out)
        self.assertEqual(meta["lines"][0]["edges"], cfg["lines"][0]["edges"])
        self.assertNotIn("truth", meta)
        self.assertEqual(len(list((out / "slots").glob("*.png"))), sum(map(len, labels.values())))
        with Image.open(out / "slots" / "001-001.png") as img:
            self.assertEqual(img.size, (32, 32))
        packets = [json.loads(s) for s in (out / "model.jsonl").read_text().splitlines()]
        self.assertTrue(all(set(row) == {"id", "slots", "limit"} for row in packets))
        reply = self.base / "answers.jsonl"
        reply.write_text(json.dumps({"id": "1", "candidates": [labels["1"], "?"]}) + "\n")
        audit = json.loads(self.invoke("check", out, reply))
        self.assertTrue(audit["lines"]["1"][0]["accepted"])
        self.assertEqual(audit["lines"]["1"][1]["reason"], "length")
        self.assertEqual(audit["missing_ids"], ["2"])
        # Ranking from a cache does not read either the font or the screenshot.
        (root / "input.png").unlink()
        letters.unlink()
        second = self.base / "scored"
        self.invoke("rank", out, "--out", second, "--limit", 24, "--k", 2)
        self.invoke(
            "evaluate", second, root / "unseen.json", "--out", new / "eval", "--proposals", reply
        )
        report = read_json(new / "eval/metrics.json")["summary"]
        self.assertEqual(report["reachable"], 2)
        self.assertEqual(report["model_passed"], 1)
        scan = json.loads(self.invoke("sweep", out, root / "unseen.json", "--limits", 0, 24, 50))
        self.assertEqual(scan[1]["covered"], report["covered"])
        self.assertLessEqual(scan[0]["covered"], scan[-1]["covered"])

    def test_no_signal_and_bad_edges(self):
        src = self.base / "blank.png"
        Image.new("RGB", (100, 50), "white").save(src)
        out = self.base / "manual"
        self.invoke("prepare", src, "--out", out, "--font", self.font, "--font-index", self.index)
        config = read_json(out / "job.json")
        self.assertEqual(config["grid"], "auto")
        config.update(
            grid={"step": 6, "origin": [1, 2]},
            charset="AB",
            lines=[dict(id="A", box=[5, 5, 65, 37], count=2, edges=[5, 5, 65])],
        )
        write_json(out / "job.json", config)
        self.invoke("run", out / "job.json", "--out", out / "bad", code=2)
        self.assertFalse((out / "bad").exists())
        config["lines"][0].pop("edges")
        config["lines"][0]["shape"] = "0中"
        write_json(out / "job.json", config)
        self.invoke("run", out / "job.json", "--out", out / "ok")
        meta, _ = load_evidence(out / "ok")
        limits = meta["lines"][0]["edges"]
        result = read_json(out / "ok/results.json")
        self.assertEqual(result["lines"][0]["slots"][0]["box"][2], limits[1])


class Protocol(unittest.TestCase):
    def test_abstain_and_coverage(self):
        fake = {
            "name": "case",
            "mode": "point",
            "grid": {"step": 3, "origin": [0, 0]},
            "charset": "AB",
            "charset_size": 2,
            "job_sha256": "none",
            "lines": [dict(id="a", preview=None, box=[0, 0, 6, 3], limit=5, scale=10, count=2)],
        }
        data = rank(fake, [np.array([[0.0, 0.0], [np.inf, 6.0]])])
        line = data["lines"][0]
        self.assertEqual(line["top"], [])
        self.assertEqual(line["combinations"], "0")
        s = metrics(data, {"a": "BB"})["summary"]
        self.assertEqual((s["covered"], s["reachable"]), (1, 0))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "input"
            p.write_text('{"id":"a","candidates":["AB"]}\n')
            self.assertFalse(check_proposals(data, p)["lines"]["a"][0]["accepted"])
            p.write_text('{"id":"a","candidates":[]}\n' * 2)
            with self.assertRaises(ValueError):
                check_proposals(data, p)

    def test_only_one_report_is_served(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "test.html"
            path.write_text("example")
            srv, route = viewer(path, 0)
            with srv:
                t = threading.Thread(target=srv.serve_forever, daemon=True)
                t.start()
                try:
                    url = f"http://127.0.0.1:{srv.server_port}"
                    request = build_opener(ProxyHandler({})).open
                    with request(url + route, timeout=5) as response:
                        self.assertEqual(response.read(), b"example")
                    for endpoint in ["/", "/test.html", route + "/../"]:
                        with self.assertRaises(HTTPError):
                            request(url + endpoint, timeout=3)
                finally:
                    srv.shutdown()
                    t.join(5)
