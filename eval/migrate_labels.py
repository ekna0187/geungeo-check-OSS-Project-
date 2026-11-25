"""옛 라벨 체계로 만든 정답 파일 → 라벨 체계 v3 양식으로 변환 (여러 개를 하나로 합칠 수도 있다)

    # 개발용 20건 + 이전 평가용 10건을 v3 개발용 30건으로 합치기
    python eval/migrate_labels.py eval/labels_A eval/labels_H --out eval/labels_D

- 원본 파일은 그대로 둔다 (지우거나 덮어쓰지 않는다).
- 문장 라벨: animal → scope:animal_to_human, overgeneral → scope:group_generalization, justso → naturalistic
  바뀐 줄의 note 앞에 [v3 변환: 옛 → 새] 를 붙인다.
- 기사 체크: 새 칸(ci 신뢰구간, limitations 연구 한계)을 빈칸으로 추가한다. 기존 값은 그대로.
- 변환은 출발점일 뿐이다. certainty(확정적 표현) 같은 새 라벨은 사람이 다시 보고 붙여야 한다.
"""

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geungeo import labels as L  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", help="옛 정답 prefix (예: eval/labels_A eval/labels_H)")
    ap.add_argument("--out", required=True, help="새 정답 prefix (예: eval/labels_D)")
    args = ap.parse_args()
    if any(os.path.abspath(args.out) == os.path.abspath(p) for p in args.inputs):
        sys.exit("--out 은 원본과 다른 이름이어야 해요 (원본을 덮어쓰지 않아요).")

    sent_rows, art_rows, changed, seen = [], [], 0, set()
    for prefix in args.inputs:
        for r in csv.DictReader(open(prefix + "_sentences.csv", encoding="utf-8-sig")):
            if r["article"] in seen and r["no"] == "1":
                sys.exit(f"기사 id가 겹쳐요: {r['article']}")
            old, new = r["label"].strip(), L.migrate_cell(r["label"])
            if L.normalize(old) != L.normalize(new) or any(t in L.MIGRATION for t in L.tokens(old)):
                tag = f"[v3 변환: {old} → {new}]"
                r["note"] = (tag + " " + r.get("note", "")).strip()
                changed += 1
            r["label"] = new
            sent_rows.append({k: r.get(k, "") for k in ["article", "no", "sentence", "label", "note"]})
        seen |= {r["article"] for r in sent_rows}
        apath = prefix + "_articles.csv"
        if os.path.exists(apath):
            for r in csv.DictReader(open(apath, encoding="utf-8-sig")):
                art_rows.append({"article": r["article"], **{c: r.get(c, "") for c in L.CHECK_IDS},
                                 "note": r.get("note", "")})

    with open(args.out + "_sentences.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["article", "no", "sentence", "label", "note"])
        w.writeheader()
        w.writerows(sent_rows)
    with open(args.out + "_articles.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["article", *L.CHECK_IDS, "note"])
        w.writeheader()
        w.writerows(art_rows)

    n_art = len({r["article"] for r in sent_rows})
    n_lab = sum(1 for r in sent_rows if r["label"])
    print(f"기사 {n_art}건 · 문장 {len(sent_rows)}개 · 라벨 있는 문장 {n_lab}개 (옛 라벨에서 바뀐 문장 {changed}개)")
    print(f"→ {args.out}_sentences.csv, {args.out}_articles.csv")
    print("새로 채울 것: 기사 체크의 ci, limitations 칸 / 필요한 문장에 certainty 라벨, scope 하위 유형 확인")


if __name__ == "__main__":
    main()
