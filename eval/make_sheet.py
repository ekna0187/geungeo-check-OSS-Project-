"""기사 텍스트 파일들 → 라벨링 양식(CSV 2개)

    python eval/make_sheet.py eval/articles --out eval/labels_A

eval/articles/ 안에 기사 하나당 .txt 파일 하나 (파일 이름 = 기사 id, 본문만 붙여 넣기).
결과:
  labels_A_sentences.csv  문장마다 한 줄. label 칸에 해당하는 패턴 id를 적는다 (여러 개면 쉼표).
  labels_A_articles.csv   기사마다 한 줄. 체크 항목마다 있음 / 없음 / 해당없음 을 적는다.
Excel에서 바로 열리도록 UTF-8(BOM)으로 저장한다. 작성 방법은 eval/GUIDE.md 참고.
"""

import argparse
import csv
import glob
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geungeo import labels as L  # noqa: E402
from geungeo.analyzer import split_sentences  # noqa: E402
from geungeo.rules import load_rules  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("articles_dir")
    ap.add_argument("--out", default="eval/labels_A")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.articles_dir, "*.txt")))
    if not files:
        sys.exit(f"{args.articles_dir} 에 .txt 기사가 없어요.")
    rules = load_rules()

    n_sent = 0
    with open(args.out + "_sentences.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["article", "no", "sentence", "label", "note"])
        for path in files:
            aid = os.path.splitext(os.path.basename(path))[0]
            text = open(path, encoding="utf-8").read()
            for i, (sent, _, _) in enumerate(split_sentences(text), 1):
                w.writerow([aid, i, sent, "", ""])
                n_sent += 1

    with open(args.out + "_articles.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["article"] + [c.id for c in rules.checks] + ["note"])
        for path in files:
            aid = os.path.splitext(os.path.basename(path))[0]
            w.writerow([aid] + [""] * len(rules.checks) + [""])

    print(f"기사 {len(files)}건, 문장 {n_sent}개")
    print(f"→ {args.out}_sentences.csv, {args.out}_articles.csv")
    print("라벨 (v3): " + ", ".join(L.LABELS) + "   여러 개는 causal;leap 처럼")
    print("  scope 하위 유형: " + ", ".join(f"scope:{k}" for k in L.SCOPE_SUBTYPES))
    print("체크 id: " + ", ".join(c.id for c in rules.checks) + "  (있음 / 없음 / 해당없음)")


if __name__ == "__main__":
    main()
