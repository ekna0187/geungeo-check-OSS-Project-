"""라벨 CSV를 브라우저에서 읽기 쉬운 화면(HTML)으로 바꾼다. 엑셀 없이 검토할 때 쓴다.

  python eval/review_labels.py eval/labels_H
  → eval/labels_H_review.html 이 만들어지고 브라우저로 열린다.

기사마다 모든 문장을 번호와 함께 보여주고, 라벨이 붙은 문장은 색으로 칠한다.
(도구·LLM의 예측은 보여주지 않는다. 정답 검토에만 쓴다.)
"""

import argparse
import csv
import html
import os
import sys
import webbrowser
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geungeo import labels as L  # noqa: E402

COLORS = {k: v[1] for k, v in L.LABELS.items()}
CHECKS = [("sample", "표본 수"), ("source", "연구 출처"), ("design", "연구 설계"), ("effect", "효과 크기"),
          ("pvalue", "p값"), ("ci", "신뢰구간"), ("replication", "재현·후속 연구"), ("limitations", "연구 한계")]


def label_name(tok):
    try:
        return L.info(tok)[0]
    except KeyError:
        return f"⚠ 알 수 없는 라벨: {tok}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix", help="예: eval/labels_H")
    ap.add_argument("--no-open", action="store_true")
    args = ap.parse_args()

    sents = defaultdict(list)
    for r in csv.DictReader(open(args.prefix + "_sentences.csv", encoding="utf-8-sig")):
        sents[r["article"]].append(r)
    arts = {}
    if os.path.exists(args.prefix + "_articles.csv"):
        arts = {r["article"]: r for r in csv.DictReader(open(args.prefix + "_articles.csv", encoding="utf-8-sig"))}

    total = sum(1 for rows in sents.values() for r in rows if r["label"].strip())
    out = ["<!doctype html><meta charset='utf-8'><title>라벨 검토</title>",
           "<style>body{font-family:'Malgun Gothic',sans-serif;max-width:900px;margin:24px auto;line-height:1.7;padding:0 16px}"
           "h2{border-top:2px solid #333;padding-top:16px;margin-top:40px}.s{padding:2px 4px;margin:2px 0}"
           ".n{color:#888;font-size:.85em;display:inline-block;width:2.5em}.tag{font-weight:bold;font-size:.85em}"
           ".note{color:#555;font-size:.85em;margin-left:2.5em}table{border-collapse:collapse}td{border:1px solid #ccc;padding:3px 8px}"
           "nav a{margin-right:10px}</style>",
           f"<h1>라벨 검토: {html.escape(args.prefix)}</h1>",
           f"<p>기사 {len(sents)}건 · 표시된 문장 {total}개. 엑셀(CSV)에서 고친 뒤 이 스크립트를 다시 돌리면 화면이 갱신돼요.</p>",
           "<p>" + " ".join(f"<span class='s' style='background:{c}'>{L.LABELS[k][0]} ({k})</span>" for k, c in COLORS.items()) + "</p>",
           "<nav>" + "".join(f"<a href='#{a}'>{a}</a>" for a in sents) + "</nav>"]
    for aid, rows in sents.items():
        n = sum(1 for r in rows if r["label"].strip())
        out.append(f"<h2 id='{aid}'>{aid} <small>(표시 {n}문장)</small></h2>")
        if aid in arts:
            a = arts[aid]
            cols = [(cid, name) for cid, name in CHECKS if cid in a]
            out.append("<table><tr>" + "".join(f"<td>{name}</td>" for _, name in cols) + "</tr><tr>"
                       + "".join(f"<td><b>{html.escape(a.get(cid, '') or '(빈칸)')}</b></td>" for cid, _ in cols)
                       + "</tr></table>")
            if a.get("note", "").strip():
                out.append(f"<div class='note'>메모: {html.escape(a['note'])}</div>")
        for r in rows:
            labels = L.tokens(r["label"])
            bg = COLORS.get(L.top(labels[0]), "#eee") if labels else "transparent"
            tag = " ".join(f"[{label_name(x)}]" for x in labels)
            out.append(f"<div class='s' style='background:{bg}'><span class='n'>{r['no']}</span>"
                       + (f"<span class='tag'>{html.escape(tag)}</span> " if tag else "")
                       + html.escape(r["sentence"]) + "</div>")
            if r.get("note", "").strip():
                out.append(f"<div class='note'>└ {html.escape(r['note'])}</div>")

    path = Path(args.prefix + "_review.html")
    path.write_text("\n".join(out), encoding="utf-8")
    print(f"→ {path}  (표시 {total}문장)")
    if not args.no_open:
        if hasattr(os, "startfile"):      # Windows: 기본 브라우저로 파일을 바로 연다
            os.startfile(str(path.resolve()))
        else:
            webbrowser.open(path.resolve().as_uri())


if __name__ == "__main__":
    main()
