"""검토 표(TSV)의 최종 라벨을 정답 파일에 반영한다. 원본은 _before_review 로 백업한다.

    python eval/apply_review.py eval/labels_D eval/labels_D_gpt_review.tsv

표 형식 (탭 구분, 첫 줄은 머리글):
    article  nos        label                  reason
    brain_01 2, 7       causal                 ...
    brain_01 11~13      leap                   ...
    food_06  2          미표시                  ...   ← 라벨 지우기

- 표에 있는 문장만 바뀐다. 표에 없는 문장의 라벨은 그대로 둔다.
- 바뀐 줄의 note 를 "[v3 검수] 이유" 로 바꾼다 (이전 라벨은 괄호로 남긴다).
"""

import argparse
import csv
import os
import re
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geungeo import labels as L  # noqa: E402

CLEAR = {"미표시", "없음", "-", "삭제"}


def parse_nos(cell):
    out = []
    for part in re.split(r"[,\s]+", cell.strip()):
        if not part:
            continue
        m = re.fullmatch(r"(\d+)\s*[~\-–]\s*(\d+)", part)
        if m:
            out += list(range(int(m.group(1)), int(m.group(2)) + 1))
        elif part.isdigit():
            out.append(int(part))
        else:
            raise ValueError(f"문장 번호를 읽을 수 없어요: {cell!r}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix", help="정답 prefix (예: eval/labels_D)")
    ap.add_argument("table", help="검토 표 TSV")
    args = ap.parse_args()

    path = args.prefix + "_sentences.csv"
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    index = {(r["article"], int(r["no"])): r for r in rows}

    changes, problems = [], []
    for t in csv.DictReader(open(args.table, encoding="utf-8-sig"), delimiter="\t"):
        aid, label, reason = t["article"].strip(), t["label"].strip(), (t.get("reason") or "").strip()
        new = "" if label in CLEAR else L.migrate_cell(label)
        bad = L.unknown(new)
        if bad:
            problems.append(f"{aid} {t['nos']}: 알 수 없는 라벨 {sorted(bad)}")
            continue
        for no in parse_nos(t["nos"]):
            r = index.get((aid, no))
            if r is None:
                problems.append(f"{aid} {no}: 그런 문장이 없어요")
                continue
            old = r["label"].strip()
            if L.migrate_cell(old) != new:
                changes.append((aid, no, old or "(없음)", new or "(없음)"))
            r["label"] = new
            r["note"] = f"[v3 검수] {reason}" + (f" (이전: {old})" if old and L.migrate_cell(old) != new else "")

    if problems:
        print("⚠ 반영하지 못한 줄:")
        for p in problems:
            print("  " + p)

    backup = args.prefix + "_sentences_before_review.csv"
    if not os.path.exists(backup):
        shutil.copyfile(path, backup)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["article", "no", "sentence", "label", "note"])
        w.writeheader()
        w.writerows({k: r.get(k, "") for k in ["article", "no", "sentence", "label", "note"]} for r in rows)

    print(f"바뀐 문장 {len(changes)}개 (원본 백업: {backup})")
    for aid, no, old, new in changes:
        print(f"  {aid:<10} {no:>3}  {old}  →  {new}")
    n = sum(1 for r in rows if r["label"].strip())
    print(f"→ {path}  (라벨 있는 문장 {n}개)")


if __name__ == "__main__":
    main()
