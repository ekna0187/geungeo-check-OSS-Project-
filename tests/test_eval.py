"""평가 도구 테스트: 예시 라벨(eval/sample)로 지표 계산이 맞는지"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "eval"))
from evaluate import (agreement, cohen_kappa, eval_checks, eval_sentences,  # noqa: E402
                      load_articles, load_sentences, predict)

from geungeo import labels as L  # noqa: E402
from geungeo.rules import load_rules  # noqa: E402

S = os.path.join(os.path.dirname(__file__), "..", "eval", "sample")
RULES = load_rules()


def test_kappa_known_values():
    assert cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0
    assert abs(cohen_kappa([1, 0, 1, 0], [1, 1, 0, 0]) - 0.0) < 1e-9


def test_sample_evaluation_runs_and_counts():
    rows = predict(load_sentences(os.path.join(S, "labels_A")), RULES)
    for r in rows:
        r["gold"].discard("leap")
    res = eval_sentences(rows, list(L.LABELS))   # 옛 라벨은 새 체계로 바뀌어 채점됨
    assert res["vague"]["TP"] == 2 and res["vague"]["FP"] == 0
    assert res["scope"]["FN"] == 1           # 옛 animal → scope. 문장을 넘나드는 비약은 규칙이 놓친다
    checks = eval_checks(rows, load_articles(os.path.join(S, "labels_A")), RULES)
    assert all(m["accuracy"] == 1.0 for m in checks.values())


def test_sample_agreement():
    a, b = (os.path.join(S, f"labels_{x}") for x in "AB")
    ag = agreement(load_sentences(a), load_sentences(b), load_articles(a), load_articles(b),
                   list(L.LABELS), RULES)
    assert ag["sentences_compared"] == 10
    assert ag["patterns"]["naturalistic"] == 1.0 and ag["patterns"]["vague"] < 1.0   # 옛 justso → naturalistic
