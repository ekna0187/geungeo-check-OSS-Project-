"""patterns.yaml 의 예문이 의도대로 잡히는지 검사.

- examples.flag 의 문장은 그 패턴으로 반드시 잡혀야 함
- examples.pass 의 문장은 그 패턴으로 잡히면 안 됨
패턴을 고치거나 추가하면 이 테스트가 기존 탐지가 깨졌는지 알려 줍니다.
"""

import pytest

from geungeo.analyzer import analyze, analyze_sentence, split_sentences
from geungeo.rules import load_rules

RULES = load_rules()
FLAG = [(p.id, s) for p in RULES.patterns for s in p.examples.get("flag", [])]
PASS = [(p.id, s) for p in RULES.patterns for s in p.examples.get("pass", [])]


@pytest.mark.parametrize("pid,sentence", FLAG)
def test_flag_examples(pid, sentence):
    assert pid in analyze_sentence(sentence, RULES), f"[{pid}] 잡혀야 하는데 안 잡힘: {sentence}"


@pytest.mark.parametrize("pid,sentence", PASS)
def test_pass_examples(pid, sentence):
    assert pid not in analyze_sentence(sentence, RULES), f"[{pid}] 잡히면 안 되는데 잡힘: {sentence}"


def test_every_pattern_has_examples():
    for p in RULES.patterns:
        assert p.examples.get("flag"), f"{p.id}: flag 예문이 없음"
        assert p.examples.get("pass"), f"{p.id}: pass 예문이 없음"


def test_quote_is_marked_but_still_checked():
    rep = analyze("한 교수는 “여자는 원래 길을 잘 못 찾는다”고 말했다.", rules=RULES)
    s = rep.sentences[0]
    assert s.quoted
    assert any(f.pattern_id == "overgeneral" for f in s.findings)


def test_critical_context_is_skipped():
    rep = analyze("‘여자는 원래 길을 잘 못 찾는다’는 속설은 사실이 아니다.", rules=RULES)
    s = rep.sentences[0]
    assert s.critical and not s.findings and s.skipped


def test_sentence_offsets_match_text():
    text = "첫 문장이다. 둘째 문장이다!\n\n셋째 문단이다?"
    for sent, start, end in split_sentences(text):
        assert text[start:end].strip() == sent.strip()


# ── 기사 단위 체크 (빠진 정보) ──────────────────────────────────────
from geungeo.analyzer import check_article

MISSING = [(c.id, t) for c in RULES.checks for t in c.examples.get("missing", [])]
PRESENT = [(c.id, t) for c in RULES.checks for t in c.examples.get("present", [])]


@pytest.mark.parametrize("cid,text", MISSING)
def test_check_reports_missing(cid, text):
    res = {c.id: c.present for c in check_article(text, RULES)}
    assert res.get(cid) is False, f"[{cid}] '없음'이어야 하는데 {res.get(cid)}: {text}"


@pytest.mark.parametrize("cid,text", PRESENT)
def test_check_reports_present(cid, text):
    res = {c.id: c.present for c in check_article(text, RULES)}
    assert res.get(cid) is True, f"[{cid}] '있음'이어야 하는데 {res.get(cid)}: {text}"


def test_checks_skip_non_research_articles():
    assert check_article("오늘 서울은 맑고 기온이 15도까지 오르겠다.", RULES) == []


def test_every_check_has_examples():
    for c in RULES.checks:
        assert c.examples.get("missing") and c.examples.get("present"), c.id
