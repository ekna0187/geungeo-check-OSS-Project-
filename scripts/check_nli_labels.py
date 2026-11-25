"""NLI 모델이 제대로 동작하는지, 라벨 순서가 맞는지 확인하는 스크립트 (처음 한 번 실행)

    python scripts/check_nli_labels.py
    python scripts/check_nli_labels.py --model ehdwns1516/klue-roberta-base-kornli

1) 정답이 뻔한 문장 쌍 3개(함의/중립/모순)로 라벨 순서가 맞는지 확인하고
2) 근거체크가 실제로 던질 문장 쌍(기사 예시)에서 모델이 어떻게 판단하는지 보여준다.
라벨 순서가 틀리면 --order 로 바꿔서 다시 실행: --order contradiction,neutral,entailment
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geungeo.nli import DEFAULT_MODEL, NLIChecker  # noqa: E402

CALIBRATION = [
    ("entailment", "철수는 사과와 배를 샀다.", "철수는 사과를 샀다."),
    ("contradiction", "철수는 지금 집에 있다.", "철수는 지금 집에 없다."),
    ("neutral", "철수는 대학생이다.", "철수는 키가 크다."),
]
DOMAIN = [
    ("비약 (동물 → 사람 + 조언)", "생쥐를 대상으로 한 연구에서 커피 성분이 특정 지표에 영향을 보였다.",
     "사람도 치매 예방을 위해 매일 커피 세 잔을 마셔야 한다."),
    ("비약 (과잉 일반화)", "한 연구에서 남성이 여성보다 길찾기 과제의 평균 점수가 높았고, 그 차이는 통계적으로 유의했다.",
     "여자는 원래 길을 잘 못 찾는다."),
    ("비약 아님 (요약)", "연구팀은 성인 1200명을 조사했고, 하루 7시간 미만 자는 사람에게서 우울 증상이 더 자주 나타났다.",
     "잠이 짧은 사람에게서 우울 증상이 더 자주 관찰됐다."),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--order", default=None, help="라벨 순서, 예: entailment,neutral,contradiction")
    args = ap.parse_args()
    order = args.order.split(",") if args.order else None

    chk = NLIChecker(args.model, label_order=order)
    print(f"모델: {args.model}")
    print(f"모델 설정의 라벨 이름: {chk.model.config.id2label}")
    print(f"사용하는 라벨 순서: {chk.label_order}\n")

    print("[1] 라벨 순서 확인 (정답이 뻔한 쌍)")
    ok = 0
    for gold, p, h in CALIBRATION:
        probs = chk._classify(p, h)
        pred = max(probs, key=probs.get)
        ok += pred == gold
        print(f"  정답 {gold:<13} 예측 {pred:<13} {'✓' if pred == gold else '✗'}   {p} → {h}")
    print(f"  {ok}/3 일치" + ("" if ok == 3 else "  ← 라벨 순서가 다를 수 있어요. --order 를 바꿔 다시 실행하세요."))

    print("\n[2] 근거체크에서 쓸 문장 쌍")
    for name, p, h in DOMAIN:
        probs = chk._classify(p, h)
        ent = next((v for k, v in probs.items() if k.startswith("entail")), 0)
        print(f"  {name:<22} 함의 확률 {ent:.2f} → {'비약 표시' if ent < chk.threshold else '통과'}")


if __name__ == "__main__":
    main()
