"""같은 연구를 다룬 여러 기사에서, 같은(거의 같은) 문장이 서로 다른 라벨을 받았는지 찾는다.

    python eval/check_consistency.py eval/labels_D
    python eval/check_consistency.py eval/labels_D --threshold 0.75   # 더 느슨하게

라벨링을 마칠 때마다 돌린다. 문제가 있으면 목록을 보여주고 종료 코드 1로 끝난다.

- 문장을 비교할 때 띄어쓰기·따옴표·문장부호·언론사 머리말([OO일보] 등)은 무시한다.
- 비슷한 문장이면서 라벨이 다르면 '불일치', 라벨이 같으면 '일치'로 센다.
- 같은 연구를 다룬 기사 묶음(서로 비슷한 문장이 2개 이상인 기사 쌍)도 알려준다.
"""

import argparse
import csv
import os
import re
import sys
from collections import defaultdict
from difflib import SequenceMatcher

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geungeo import labels as L  # noqa: E402


BOILERPLATE = re.compile(r"무단|전재|재배포|Copyright|ⓒ|©|@|기자$|퀴즈|추천합니다|UNMASK|페르소나|관련기사|글자크기")


def norm(s):
    if BOILERPLATE.search(s):
        return ""                                         # 저작권 문구·기자 이메일·퀴즈 등은 비교하지 않음
    s = re.sub(r"^\[[^\]]{1,30}\]\s*", "", s)                 # [이데일리 기자] 같은 머리말
    s = re.sub(r"(교신저자|제1저자|연구팀의|연구팀은)\s*", "", s)
    return re.sub(r"[\s\"'“”‘’「」『』()\[\],.·…~!?-]", "", s)


def bigrams(s):
    return {s[i:i + 2] for i in range(len(s) - 1)}


def jaccard(a, b):
    A, B = bigrams(a), bigrams(b)
    return len(A & B) / len(A | B) if A and B else 0.0


def similar(a, b, threshold):
    if min(len(a), len(b)) < 15:
        return 0.0
    m = SequenceMatcher(None, a, b, autojunk=False)
    if m.real_quick_ratio() < threshold or m.quick_ratio() < threshold:
        return 0.0
    return m.ratio()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix", help="정답 prefix (예: eval/labels_D)")
    ap.add_argument("--threshold", type=float, default=0.8, help="문장 유사도 기준 (0~1, 기본 0.8)")
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.prefix + "_sentences.csv", encoding="utf-8-sig")))
    for r in rows:
        r["_n"] = norm(r["sentence"])
        r["_lab"] = L.normalize(r["label"])

    pairs = defaultdict(list)       # (기사1, 기사2) → [(유사도, r1, r2)]
    for i, a in enumerate(rows):
        for b in rows[i + 1:]:
            if a["article"] == b["article"] or not a["_n"] or not b["_n"]:
                continue
            sim = similar(a["_n"], b["_n"], args.threshold)
            if sim >= args.threshold:
                pairs[tuple(sorted((a["article"], b["article"])))].append((sim, a, b))

    if not pairs:
        print("비슷한 문장을 가진 기사 쌍이 없어요.")
        return
    bad = 0
    print(f"같은 연구를 다룬 것으로 보이는 기사 쌍 (비슷한 문장 수):")
    for (x, y), items in sorted(pairs.items(), key=lambda kv: -len(kv[1])):
        print(f"  {x} ↔ {y}: {len(items)}문장")
    print()
    for (x, y), items in pairs.items():
        for sim, a, b in items:
            if a["_lab"] != b["_lab"]:
                bad += 1
                la = a["label"].strip() or "(미표시)"
                lb = b["label"].strip() or "(미표시)"
                print(f"⚠ 불일치 (유사도 {sim:.2f})")
                print(f"   {a['article']} {a['no']:>3} [{la}] {a['sentence'][:70]}")
                print(f"   {b['article']} {b['no']:>3} [{lb}] {b['sentence'][:70]}")
    # 2단계: 같은 연구로 보이는 기사 쌍(비슷한 문장 3개 이상)에서는, 라벨이 붙은 문장마다
    # 상대 기사에서 가장 비슷한 문장(어순이 바뀐 바꿔 쓰기 포함)을 찾아 라벨을 비교한다.
    by_art = defaultdict(list)
    for r in rows:
        by_art[r["article"]].append(r)
    exact = {(id(a), id(b)) for items in pairs.values() for _, a, b in items}
    soft = 0
    for (x, y), items in pairs.items():
        if len(items) < 3:
            continue
        for src, dst in ((x, y), (y, x)):
            for a in by_art[src]:
                if not a["_lab"] or not a["_n"]:
                    continue
                ranked = sorted(((jaccard(a["_n"], b["_n"]) if b["_n"] else 0, k) for k, b in enumerate(by_art[dst])),
                                reverse=True)
                score, k = ranked[0]
                second = ranked[1][0] if len(ranked) > 1 else 0
                best = by_art[dst][k]
                # 겹침이 어느 정도 있고(0.25 이상), 두 번째 후보보다 확실히 비슷할 때만 '같은 내용'으로 본다
                if score >= 0.25 and score >= 2 * second and best["_lab"] != a["_lab"] \
                        and (id(a), id(best)) not in exact \
                        and (id(best), id(a)) not in exact:
                    soft += 1
                    print(f"△ 확인 필요 (바꿔 쓴 문장일 수 있음, 겹침 {score:.2f})")
                    print(f"   {a['article']} {a['no']:>3} [{a['label'].strip()}] {a['sentence'][:70]}")
                    print(f"   {best['article']} {best['no']:>3} [{best['label'].strip() or '(미표시)'}] {best['sentence'][:70]}")
    n = sum(len(v) for v in pairs.values())
    print(f"\n비슷한 문장 {n}쌍 중 라벨 불일치 {bad}쌍 · 바꿔 쓴 문장 확인 필요 {soft}건")
    if bad:
        print("→ 같은 문장에는 같은 라벨을 붙이고, 다르게 붙여야 한다면 note에 이유를 적어 주세요.")
        sys.exit(1)


if __name__ == "__main__":
    main()
