#!/usr/bin/env python3
"""Compare grouped text predictions against labeled lines in UTF-8 JSON files."""

import argparse
import json
from pathlib import Path


def distance(a, b):
    """Levenshtein distance over Unicode code points."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        row = [i]
        for j, cb in enumerate(b, 1):
            row.append(min(row[-1] + 1, prev[j] + 1, prev[j - 1] + (ca != cb)))
        prev = row
    return prev[-1]


def _validate(data, label):
    if not isinstance(data, dict):
        raise ValueError(f"{label} 必须是对象")
    for sample, lines in data.items():
        if not isinstance(sample, str) or not isinstance(lines, dict):
            raise ValueError(f"{label} 必须以样本名映射行对象")
        for line, text in lines.items():
            if not isinstance(line, str) or not isinstance(text, str):
                raise ValueError(f"{label} 的行号和文本必须是字符串")


def score(truth, prediction, config=None):
    _validate(truth, "真值")
    _validate(prediction, "预测")
    config = config or {}
    extra_samples = sorted(set(prediction) - set(truth))
    extra_lines = {
        s: sorted(set(ls) - set(truth.get(s, {})))
        for s, ls in prediction.items()
        if set(ls) - set(truth.get(s, {}))
    }
    records = {}
    for sample, lines in truth.items():
        for line, expected in lines.items():
            actual = prediction.get(sample, {}).get(line, "")
            records[(sample, line)] = dict(
                reference_characters=len(expected),
                predicted_characters=len(actual),
                position_correct=sum(x == y for x, y in zip(expected, actual)),
                edits=distance(expected, actual),
                exact=int(expected == actual and bool(expected)),
                missing=int(line not in prediction.get(sample, {})),
                empty=int(not actual),
                lines=1,
            )

    def aggregate(keys):
        keys = list(keys)
        result = {
            k: sum(records[key][k] for key in keys)
            for k in (
                "lines",
                "reference_characters",
                "predicted_characters",
                "position_correct",
                "edits",
                "exact",
                "missing",
                "empty",
            )
        }
        n = result["reference_characters"]
        result["cer"] = result["edits"] / n if n else None
        result["position_accuracy"] = result["position_correct"] / n if n else None
        result["line_accuracy"] = result["exact"] / len(keys) if keys else None
        return result

    groups = {}
    for name, selection in config.get("groups", {}).items():
        keys = []
        for sample, ids in selection.items():
            for line in ids:
                key = (sample, line)
                if key not in records:
                    raise ValueError(f"分组 {name} 引用了未知行 {sample}/{line}")
                if key in keys:
                    raise ValueError(f"分组 {name} 重复引用了 {sample}/{line}")
                keys.append(key)
        groups[name] = aggregate(keys)
    duplicates = config.get("duplicates", [])
    for pair in duplicates:
        if len(pair) != 2 or any(s not in truth for s in pair):
            raise ValueError(f"无效的重复样本声明 {pair}")
        if truth[pair[0]] != truth[pair[1]]:
            raise ValueError(f"声明为重复的样本真值不同 {pair}")
    return {
        "overall": aggregate(records),
        "groups": groups,
        "samples": {s: aggregate(k for k in records if k[0] == s) for s in truth},
        "duplicates": duplicates,
        "extra_samples": extra_samples,
        "extra_lines": extra_lines,
    }


def compare_to_baseline(truth, prediction, baseline, config=None):
    """Count per-position changes, plus overhanging tails, on truth's coordinates."""
    _validate(truth, "真值")
    _validate(prediction, "预测")
    _validate(baseline, "基线")
    config = config or {}
    records = {}
    fields = (
        "fixed",
        "broken",
        "changed_wrong",
        "unchanged_right",
        "unchanged_wrong",
        "baseline_tail_chars",
        "current_tail_chars",
        "tail_changed_positions",
        "baseline_missing_lines",
        "current_missing_lines",
    )
    for sample, lines in truth.items():
        for ident, expected in lines.items():
            old = baseline.get(sample, {}).get(ident, "")
            new = prediction.get(sample, {}).get(ident, "")
            record = dict.fromkeys(fields, 0)
            changes = []
            for i, target in enumerate(expected):
                before = old[i] if i < len(old) else None
                after = new[i] if i < len(new) else None
                if before == after:
                    key = "unchanged_right" if before == target else "unchanged_wrong"
                elif after == target:
                    key = "fixed"
                elif before == target:
                    key = "broken"
                else:
                    key = "changed_wrong"
                record[key] += 1
                if before != after:
                    changes.append(
                        {
                            "position": i + 1,
                            "category": key,
                            "reference": target,
                            "baseline": before,
                            "current": after,
                        }
                    )
            old_tail, new_tail = old[len(expected) :], new[len(expected) :]
            record["baseline_tail_chars"] = len(old_tail)
            record["current_tail_chars"] = len(new_tail)
            record["tail_changed_positions"] = sum(
                (old_tail[i] if i < len(old_tail) else None)
                != (new_tail[i] if i < len(new_tail) else None)
                for i in range(max(len(old_tail), len(new_tail)))
            )
            record["baseline_missing_lines"] = int(ident not in baseline.get(sample, {}))
            record["current_missing_lines"] = int(ident not in prediction.get(sample, {}))
            record["changes"] = changes
            records[(sample, ident)] = record

    def aggregate(keys):
        keys = list(keys)
        return {name: sum(records[key][name] for key in keys) for name in fields}

    groups = {}
    for name, selection in config.get("groups", {}).items():
        keys = [(sample, ident) for sample, ids in selection.items() for ident in ids]
        if len(keys) != len(set(keys)) or any(key not in records for key in keys):
            raise ValueError(f"分组 {name} 包含重复或未知行")
        groups[name] = aggregate(keys)
    return {
        "overall": aggregate(records),
        "groups": groups,
        "samples": {s: aggregate(k for k in records if k[0] == s) for s in truth},
        "lines": {s: {i: records[s, i] for i in lines} for s, lines in truth.items()},
    }


def diagnostic_text(item):
    return (
        f"改对 {item['fixed']} · 改错 {item['broken']} · 错换错 {item['changed_wrong']} · "
        f"尾部 基线 {item['baseline_tail_chars']} / 当前 {item['current_tail_chars']} "
        f"/ 变化 {item['tail_changed_positions']}"
    )


def render_html(truth, prediction, config=None, baseline=None):
    """Render an offline report. User-provided text is always HTML-escaped."""
    from html import escape

    result = score(truth, prediction, config)
    previous = score(truth, baseline, config) if baseline is not None else None
    diagnostic = (
        compare_to_baseline(truth, prediction, baseline, config) if baseline is not None else None
    )

    def number(v):
        return "—" if v is None else f"{v:.2%}"

    def metrics(info):
        return (
            f"整句 {info['exact']}/{info['lines']} · "
            f"逐位 {info['position_correct']}/{info['reference_characters']} · "
            f"CER {number(info['cer'])} · 缺失 {info['missing']} · 空预测 {info['empty']}"
        )

    def compare(expected, actual):
        # Color by absolute character position, just like position_correct.
        cells = []
        for i in range(max(len(expected), len(actual))):
            if i >= len(actual):
                cells.append('<span class="missing" title="缺失">∅</span>')
            elif i >= len(expected) or expected[i] != actual[i]:
                cells.append('<span class="wrong">' + escape(actual[i]) + "</span>")
            else:
                cells.append(escape(actual[i]))
        return "".join(cells) or '<span class="muted">（空）</span>'

    pieces = [
        """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>文字恢复回测报告</title><style>
:root{font-family:system-ui,'Microsoft YaHei',sans-serif;color:#162b35;background:#f3f7f7}
body{max-width:1080px;margin:auto;padding:24px 18px 60px;line-height:1.6}
h1{font-size:1.8rem;margin-bottom:0} h2{margin-top:1.8rem}
.warn{background:#fff5dc;border:1px solid #e7c879;border-radius:8px;padding:10px 14px}
.card,details{background:white;border:1px solid #d8e1e1;border-radius:8px;margin:10px 0;padding:10px 14px}
summary{cursor:pointer;font-weight:600;overflow-wrap:anywhere} .line{margin:6px 0;background:#f9fbfb}
.line p{margin:5px 0;overflow-wrap:anywhere;white-space:pre-wrap}.muted{color:#61727a}
.wrong{background:#ffdddd;color:#a20e21;border-radius:2px}.missing{background:#fff0c7;color:#825100}
.table{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:.95rem}th,td{padding:8px;border-bottom:1px solid #e4eaea;text-align:left;vertical-align:top}td:first-child{overflow-wrap:anywhere}
</style></head><body><h1>文字恢复回测报告</h1>
<p class="warn">此报告包含预测和原文，默认折叠逐行内容。HTML 文件内嵌全部数据，请谨慎分享。</p>
<p class="muted">错字与多出字符标红，缺失位置显示 ∅。逐位结果按下标比较，CER 按编辑距离计算。空预测和未提供的行均计失分。</p>"""
    ]
    pieces.append(
        '<div class="card"><strong>总体</strong><br>当前 ' + escape(metrics(result["overall"]))
    )
    if previous:
        pieces.append("<br>基线 " + escape(metrics(previous["overall"])))
        pieces.append("<br>逐位变化 " + escape(diagnostic_text(diagnostic["overall"])))
    pieces.append("</div>")
    if diagnostic:
        pieces.append(
            '<p class="muted">改对、改错和错换错按真值字符位置计算。缺失位置视为错误，原文之后的字符单独列作尾部，不使用编辑距离对齐。</p>'
        )
    if result["duplicates"]:
        pairs = "、".join("/".join(p) for p in result["duplicates"])
        pieces.append('<p class="warn">重复样本在总体中均计入：' + escape(pairs) + "</p>")
    if result["extra_samples"] or result["extra_lines"]:
        pieces.append(
            '<p class="warn">预测含有真值之外的样本或行，未计入指标：'
            + escape(str(result["extra_lines"]))
            + " "
            + escape(str(result["extra_samples"]))
            + "</p>"
        )
    if result["groups"]:
        pieces.append("<h2>分组</h2>")
        for name, info in result["groups"].items():
            pieces.append(
                "<details><summary>" + escape(name) + " · " + escape(metrics(info)) + "</summary>"
            )
            if previous:
                pieces.append(
                    '<p class="muted">基线 ' + escape(metrics(previous["groups"][name])) + "</p>"
                )
            if diagnostic:
                pieces.append(
                    '<p class="muted">逐位变化 '
                    + escape(diagnostic_text(diagnostic["groups"][name]))
                    + "</p>"
                )
            pieces.append('<p class="muted">包含的样本与行</p><ul>')
            for sample, ids in config["groups"][name].items():
                pieces.append("<li>" + escape(sample) + " · " + escape("、".join(ids)) + "</li>")
            pieces.append("</ul></details>")
    pieces.append("<h2>按样本查看</h2>")
    for sample, lines in truth.items():
        pieces.append(
            "<details><summary>"
            + escape(sample)
            + " · "
            + escape(metrics(result["samples"][sample]))
            + "</summary>"
        )
        if previous:
            pieces.append(
                '<p class="muted">基线 ' + escape(metrics(previous["samples"][sample])) + "</p>"
            )
        if diagnostic:
            pieces.append(
                '<p class="muted">逐位变化 '
                + escape(diagnostic_text(diagnostic["samples"][sample]))
                + "</p>"
            )
        for line, expected in lines.items():
            exists = line in prediction.get(sample, {})
            actual = prediction.get(sample, {}).get(line, "")
            status = (
                "正确"
                if expected == actual and bool(expected)
                else "缺失"
                if not exists
                else "空预测"
                if not actual
                else "有差异"
            )
            pieces.append(
                '<details class="line"><summary>第 '
                + escape(line)
                + " 行 · "
                + status
                + " · 编辑距离 "
                + str(distance(expected, actual))
                + (
                    " · " + escape(diagnostic_text(diagnostic["lines"][sample][line]))
                    if diagnostic
                    else ""
                )
                + "</summary>"
            )
            pieces.append("<p>预测　" + compare(expected, actual) + "</p>")
            pieces.append(
                "<p>原文　" + (escape(expected) or '<span class="muted">（空）</span>') + "</p>"
            )
            if baseline is not None:
                old = baseline.get(sample, {}).get(line, "")
                old_status = "（缺失）" if line not in baseline.get(sample, {}) else ""
                pieces.append("<p>基线　" + compare(expected, old) + " " + old_status + "</p>")
            pieces.append("</details>")
        pieces.append("</details>")
    pieces.append("</body></html>")
    return "".join(pieces)


def main():
    p = argparse.ArgumentParser(description="按样本与分组评测逐字准确率、整句准确率及 CER")
    p.add_argument("truth", type=Path)
    p.add_argument("prediction", type=Path)
    p.add_argument("--config", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--html", type=Path, help="生成单文件离线报告")
    p.add_argument("--baseline", type=Path, help="旧版预测 JSON，用于报告对照")
    args = p.parse_args()

    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    truth = read(args.truth)
    prediction = read(args.prediction)
    config = read(args.config) if args.config else None
    baseline = read(args.baseline) if args.baseline else None
    data = score(truth, prediction, config)
    if baseline is not None:
        data["comparison"] = compare_to_baseline(truth, prediction, baseline, config)

    def show(name, d):
        cer = "无" if d["cer"] is None else f"{d['cer']:.2%}"
        print(
            f"{name}: 整句 {d['exact']}/{d['lines']}，逐位 {d['position_correct']}/{d['reference_characters']}，编辑 {d['edits']}，CER {cer}，缺失 {d['missing']}，空预测 {d['empty']}"
        )

    show("总体", data["overall"])
    if baseline is not None:
        print("总体逐位变化:", diagnostic_text(data["comparison"]["overall"]))
    for name, info in data["groups"].items():
        show(name, info)
        if baseline is not None:
            print("  逐位变化:", diagnostic_text(data["comparison"]["groups"][name]))
    for name, info in data["samples"].items():
        show(name, info)
        if baseline is not None:
            print("  逐位变化:", diagnostic_text(data["comparison"]["samples"][name]))
    if data["duplicates"]:
        print("重复样本（总体均计入）:", ", ".join("/".join(p) for p in data["duplicates"]))
    if data["extra_samples"] or data["extra_lines"]:
        print("警告，预测包含真值之外的样本或行:", data["extra_samples"], data["extra_lines"])
    if args.html:
        args.html.parent.mkdir(parents=True, exist_ok=True)
        args.html.write_text(render_html(truth, prediction, config, baseline), encoding="utf-8")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
