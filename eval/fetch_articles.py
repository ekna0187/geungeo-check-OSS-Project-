"""plan.csv의 기사 URL에서 본문을 받아 평가용 폴더에 저장한다.

  python eval/fetch_articles.py                # eval/plan.csv 사용
  python eval/fetch_articles.py --plan eval/plan.csv --min-chars 300

규칙 (기계적으로, 사람이 고르지 않게):
  - dev 기사 → eval/articles/<id>.txt, holdout 기사 → eval/holdout/<id>.txt
  - 본문을 못 받았거나, 너무 짧거나, 본문에 연구 언급이 없으면 그 기사는 버리고
    같은 주제의 예비(spare) 기사를 순서대로 대신 쓴다. 대신 쓴 기사는 원래 기사의 split을 물려받는다.
  - 받은 기사 목록(제목·언론사·날짜·URL·대체 여부)은 eval/sources.csv에 남긴다.
"""

import argparse
import csv
import os
import re
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geungeo.extract import ExtractError, fetch_article  # noqa: E402

RESEARCH = re.compile(r"연구|조사|실험|논문|학술지|저널|임상|코호트")
OUT_DIR = {"dev": "eval/articles", "holdout": "eval/holdout"}


def try_fetch(row, min_chars):
    """성공하면 본문, 실패하면 (None, 이유)."""
    try:
        _, text = fetch_article(row["url"])
    except ExtractError as e:
        return None, f"받기 실패: {e}"
    except Exception as e:  # 네트워크 오류 등
        return None, f"받기 실패: {type(e).__name__}"
    if len(text) < min_chars:
        return None, f"본문이 짧음 ({len(text)}자)"
    if not RESEARCH.search(text):
        return None, "본문에 연구 언급 없음"
    return text, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default="eval/plan.csv")
    ap.add_argument("--min-chars", type=int, default=300)
    ap.add_argument("--sleep", type=float, default=1.0, help="요청 사이 대기(초)")
    ap.add_argument("--only", choices=["dev", "holdout"], help="한쪽만 받기 (이미 받은 쪽을 덮어쓰지 않게)")
    ap.add_argument("--holdout-dir", help="평가용 기사를 저장할 폴더 (기본 eval/holdout). 새 평가용은 eval/test 처럼 따로")
    args = ap.parse_args()

    if args.holdout_dir:
        OUT_DIR["holdout"] = args.holdout_dir
    rows = list(csv.DictReader(open(args.plan, encoding="utf-8-sig")))
    for d in OUT_DIR.values():
        os.makedirs(d, exist_ok=True)

    spares = {}
    for r in rows:
        if r["split"] == "spare":
            spares.setdefault(r["topic"], []).append(r)

    log, failed = [], []
    targets = [r for r in rows if r["split"] in OUT_DIR and (not args.only or r["split"] == args.only)]
    for r in targets:
        cand, note = r, ""
        while True:
            text, why = try_fetch(cand, args.min_chars)
            time.sleep(args.sleep)
            if text:
                break
            print(f"  ✗ {cand['id']} {why}")
            note += f"{cand['id']} 제외({why}); "
            if not spares.get(r["topic"]):
                cand = None
                break
            cand = spares[r["topic"]].pop(0)
            print(f"    → 예비 {cand['id']}로 대체")
        if cand is None:
            failed.append(r["id"])
            continue
        aid = r["id"]  # 파일 이름은 원래 자리(id)를 유지 → dev/holdout 배정이 바뀌지 않음
        path = os.path.join(OUT_DIR[r["split"]], aid + ".txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(text.strip() + "\n")
        print(f"  ✓ {aid} ← {cand['outlet']} | {cand['title'][:40]}")
        log.append({"article": aid, "split": r["split"], "topic": r["topic"],
                    "source_id": cand["id"], "date": cand["date"], "outlet": cand["outlet"],
                    "title": cand["title"], "url": cand["url"], "note": note.strip()})

    out_csv = ("eval/sources.csv" if not args.only else f"eval/sources_{args.only}.csv")
    if args.holdout_dir:
        out_csv = os.path.join(args.holdout_dir, "sources.csv")
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0].keys()) if log else ["article"])
        w.writeheader()
        w.writerows(log)

    n = {s: sum(1 for x in log if x["split"] == s) for s in OUT_DIR}
    print(f"\n저장: 개발용 {n['dev']}건 → eval/articles/, 평가용 {n['holdout']}건 → {OUT_DIR['holdout']}/")
    print(f"목록 → {out_csv}")
    if failed:
        print(f"예비 기사까지 다 실패한 자리: {', '.join(failed)}  "
              "(브라우저로 열어 본문을 직접 복사해 같은 이름의 .txt로 넣어 주세요)")


if __name__ == "__main__":
    main()
