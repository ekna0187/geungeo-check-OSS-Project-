"""빅카인즈 검색 결과(엑셀) → 평가용 기사 30건을 기계적으로 선정

    python eval/select_from_bigkinds.py \
        food=eval/bigkinds/NewsResult_20260818-20261118.xlsx \
        brain=eval/bigkinds/NewsResult_20260818-20261118_1.xlsx \
        gender=eval/bigkinds/NewsResult_20260818-20261118_2.xlsx \
        sleep=eval/bigkinds/NewsResult_20260818-20261118_3.xlsx \
        animal=eval/bigkinds/NewsResult_20260818-20261118_4.xlsx

선정 규칙 (사람이 내용을 보고 고르지 않도록 모두 코드로 정함):
  1. 빅카인즈가 '분석제외'(중복·예외)로 표시한 기사, URL이 없는 기사 제외
  2. 의견 글(사설·칼럼·기고·인터뷰 등)과 금융·정치·정책·사업 기사 제외 (제목 기준)
  3. 주제 단어가 제목에 있어야 함 (빅카인즈 '키워드' 열은 전문에서 뽑아 너무 넓어서 쓰지 않음)
  4. 연구를 인용해야 함: 연구·조사·실험·논문·학술지 등이 제목이나 본문 앞부분(200자)에 있어야 함
  5. 같은 제목(띄어쓰기·기호 무시)은 하나만
  6. 남은 후보에서 무작위(시드 고정)로 주제당 6건 + 예비 3건. 한 주제 안에서 같은 언론사는 최대 2건
  7. 주제마다 6건 중 4건은 개발용(dev), 2건은 최종 평가용(holdout)으로 무작위 배정
결과: eval/plan.csv  (fetch_articles.py 가 이 파일을 읽어 본문을 받는다)
"""

import argparse
import random
import re
import sys

import pandas as pd

TOPIC_TERMS = {
    "food": r"커피|식단|음식|영양제|식품|섭취|비타민|녹차|우유|과일|채소|단백질|당류|설탕|음주|식사|먹",
    "brain": r"치매|뇌|기억력|인지|알츠하이머",
    "gender": r"남녀|성별|남성|여성|남자|여자|진화심리",
    "sleep": r"수면|잠|운동|우울|스트레스|불면|걷기",   # 수면·운동·정신건강
    "animal": r"생쥐|쥐|동물실험|동물 실험|비임상|노화|마우스|원숭이",
}
RESEARCH = r"연구|조사|실험|논문|학술지|저널|분석 결과|임상|코호트"
OPINION = r"사설|칼럼|기고|오피니언|시론|시평|인터뷰|\[포럼|포럼\]|기자수첩|독자|만평|에세이|칼럼니스트|광장|논단"
NOT_NEWS = (r"금융레이더|주가|증시|상장|증권|실적|인사\]|부고|게시판|\[알림\]|분양|채용|모집|공모"
            r"|의혹|청탁|공시제|임금|행정|정책|시장 진출|진출 채비|업무협약|MOU|선거|선출|민주당|국민의힘")  # 정치·정책·사업 기사


def norm(t):
    return re.sub(r"[\W_]+", "", str(t))


def candidates(path, topic):
    x = pd.read_excel(path)
    x = x[x["분석제외 여부"].isna() & x["URL"].notna()].copy()
    title, body = (x[c].astype(str) for c in ("제목", "본문"))
    keep = (~title.str.contains(OPINION) & ~title.str.contains(NOT_NEWS)
            & title.str.contains(TOPIC_TERMS[topic])                    # 주제 단어는 제목에
            & (title + " " + body).str.contains(RESEARCH))              # 연구 언급은 제목이나 본문 앞부분에
    x = x[keep].copy()
    x["_n"] = x["제목"].map(norm)
    return x.drop_duplicates("_n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help="주제=엑셀경로")
    ap.add_argument("--per-topic", type=int, default=6)
    ap.add_argument("--holdout", type=int, default=2)
    ap.add_argument("--spare", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="eval/plan.csv")
    ap.add_argument("--exclude", nargs="*", default=[], help="이미 쓴 선정 목록(plan.csv) — 여기 있는 기사는 다시 뽑지 않음")
    ap.add_argument("--id-suffix", default="", help="기사 id 뒤에 붙일 표시 (예: t → food_t01). 기존 id와 겹치지 않게")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    rows, seen, used_urls = [], set(), set()
    for ex in args.exclude:
        old = pd.read_csv(ex)
        used_urls |= set(old["url"])
        seen |= {norm(t) for t in old["title"]}
        print(f"제외: {ex} 의 {len(old)}건")
    for spec in args.files:
        topic, path = spec.split("=", 1)
        if topic not in TOPIC_TERMS:
            sys.exit(f"알 수 없는 주제 '{topic}'. 가능한 주제: {list(TOPIC_TERMS)}")
        cand = candidates(path, topic)
        cand = cand[~cand["_n"].isin(seen) & ~cand["URL"].isin(used_urls)]   # 이미 뽑힌 기사 제외
        order = list(cand.index)
        rng.shuffle(order)
        picked, per_outlet = [], {}
        for i in order:
            outlet = cand.at[i, "언론사"]
            if per_outlet.get(outlet, 0) >= 2:
                continue
            per_outlet[outlet] = per_outlet.get(outlet, 0) + 1
            picked.append(i)
            if len(picked) == args.per_topic + args.spare:
                break
        main_ids = picked[:args.per_topic]
        hold = set(rng.sample(main_ids, args.holdout))
        for rank, i in enumerate(picked):
            r = cand.loc[i]
            split = ("spare" if rank >= args.per_topic else "holdout" if i in hold else "dev")
            rows.append({"topic": topic, "split": split, "rank": rank + 1, "date": r["일자"],
                         "outlet": r["언론사"], "title": r["제목"], "url": r["URL"],
                         "id": f"{topic}_{args.id_suffix}{rank + 1:02d}"})
            seen.add(r["_n"])
        print(f"{topic:<7} 전체 {len(pd.read_excel(path))}건 → 조건 통과 {len(cand)}건 → 선정 {len(main_ids)} + 예비 {len(picked) - len(main_ids)}")

    pd.DataFrame(rows).to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"→ {args.out}")


if __name__ == "__main__":
    main()
