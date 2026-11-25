"""기사 체크 값을 표(TSV/CSV)대로 덮어쓴다. 값은 있음/없음/해당없음만 받는다.

    python eval/set_article_checks.py eval/labels_D eval/labels_D_checks_fix.tsv

- 표에 있는 기사·칸만 바뀐다. 표에 없는 칸(예: ci, limitations)은 그대로.
- 표의 note 는 기존 note 앞부분을 대신하고, 뒤에 붙어 있던 [CI…] [한계…] 메모는 유지한다.
- 원본은 _articles_before_set.csv 로 백업한다.
"""

import argparse
import csv
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geungeo import labels as L  # noqa: E402

VALID = {"있음", "없음", "해당없음"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix")
    ap.add_argument("table")
    args = ap.parse_args()

    path = args.prefix + "_articles.csv"
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    by_id = {r["article"]: r for r in rows}
    delim = "\t" if open(args.table, encoding="utf-8-sig").readline().count("\t") else ","
    problems, changed = [], 0
    for t in csv.DictReader(open(args.table, encoding="utf-8-sig"), delimiter=delim):
        aid = (t.get("article") or t.get("article_id") or "").strip()
        r = by_id.get(aid)
        if r is None:
            problems.append(f"{aid}: 정답 파일에 없는 기사")
            continue
        for c in L.CHECK_IDS:
            if c not in t or t[c] is None:
                continue
            v = t[c].strip().replace(" ", "")
            if v not in VALID:
                problems.append(f"{aid} {c}: '{t[c][:30]}' 는 있음/없음/해당없음이 아니에요")
                continue
            if r.get(c, "").strip() != v:
                changed += 1
            r[c] = v
        if t.get("note", "").strip():
            tail = r.get("note", "").split(" | [CI:", 1)
            r["note"] = t["note"].strip() + (" | [CI:" + tail[1] if len(tail) > 1 else "")

    if problems:
        print("⚠ 반영하지 못한 값:")
        for p in problems:
            print("  " + p)
    backup = args.prefix + "_articles_before_set.csv"
    if not os.path.exists(backup):
        shutil.copyfile(path, backup)
    cols = ["article", *L.CHECK_IDS, "note"]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows({k: r.get(k, "") for k in cols} for r in rows)
    print(f"바뀐 칸 {changed}개 → {path} (원본 백업: {backup})")


if __name__ == "__main__":
    main()
