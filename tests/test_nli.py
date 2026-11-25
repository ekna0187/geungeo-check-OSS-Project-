"""NLI 비약 검사의 문장 짝짓기·판정 로직 테스트 (실제 모델 없이 가짜 분류기로)"""

from geungeo.analyzer import analyze
from geungeo.nli import NLIChecker, find_pairs

SENTS = [
    "생쥐를 대상으로 한 연구에서 커피 성분이 특정 지표에 영향을 보였다.",
    "연구진은 추가 연구가 필요하다고 밝혔다.",
    "따라서 사람도 치매 예방을 위해 매일 커피 세 잔을 마셔야 한다.",
]


def test_find_pairs_links_claim_to_preceding_evidence():
    assert find_pairs(SENTS) == [(2, [0, 1])]


def test_no_claim_no_pair():
    assert find_pairs(["연구 결과가 나왔다.", "날씨가 맑다."]) == []


def fake(entail):
    return lambda p, h: {"entailment": entail, "neutral": 1 - entail, "contradiction": 0.0}


def test_low_entailment_is_flagged_and_lead_word_removed():
    leaps = NLIChecker(classifier=fake(0.1)).check(SENTS)
    assert len(leaps) == 1 and leaps[0].claim_index == 2
    assert not leaps[0].hypothesis.startswith("따라서")


def test_high_entailment_passes():
    assert NLIChecker(classifier=fake(0.9)).check(SENTS) == []


def test_analyze_attaches_leap_finding():
    rep = analyze(" ".join(SENTS), nli=NLIChecker(classifier=fake(0.1)))
    ids = [f.pattern_id for s in rep.sentences for f in s.findings]
    assert "leap" in ids
