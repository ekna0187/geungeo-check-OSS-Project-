"""원문 연구 후보 찾기: 네트워크 없이 가짜 응답으로 단서 추출·검색·대조를 검사"""
import json

from geungeo import llm as llm_mod
from geungeo import papers as P
from geungeo.llm import LLMChecker

ARTICLE = ("이번 연구는 국제학술지 Developmental Cognitive Neuroscience에 게재됐다. "
           "제목은 ‘White matter integrity buffers the impact of screen time on inhibitory control in youth’다. 2026년 발표.")

EPMC = {"resultList": {"result": [
    {"id": "1", "source": "MED", "title": "White matter integrity buffers the impact of screen time on inhibitory control in youth.",
     "journalTitle": "Developmental Cognitive Neuroscience", "pubYear": "2026", "authorString": "Jang M, Kim J",
     "doi": "10.1016/j.dcn.2026.101"},
    {"id": "2", "source": "MED", "title": "Screen time and sleep in adolescents", "journalTitle": "Sleep",
     "pubYear": "2019", "authorString": "Lee A", "doi": "10.1/x"}]}}
XREF = {"message": {"items": [
    {"DOI": "10.1016/J.DCN.2026.101", "title": ["White matter integrity buffers the impact of screen time on inhibitory control in youth"],
     "container-title": ["Developmental Cognitive Neuroscience"], "issued": {"date-parts": [[2026, 7]]},
     "author": [{"family": "Jang", "given": "Moon"}]}]}}


def fake_get(url, timeout=12):
    return EPMC if "europepmc" in url else XREF


def test_regex_clues():
    c = P.clues_from_regex(ARTICLE)[0]
    assert c.title_en.startswith("White matter integrity")
    assert c.journal_en == "Developmental Cognitive Neuroscience"
    assert c.year == 2026


def test_year_only_from_publication_sentence():
    t = "2022년 2월부터 2024년 9월까지 모집했다. 연구는 국제학술지 eBioMedicine에 게재됐다."
    c = P.clues_from_regex(t)[0]
    assert c.year is None and c.journal_en == "eBioMedicine"


def test_find_candidates_ranks_and_dedups():
    clues, cands, notes = P.find_candidates(ARTICLE, llm=None, get=fake_get)
    assert len(cands) == 1                      # 같은 DOI는 하나로, 단서가 하나도 안 맞는 후보는 숨김
    top = cands[0]
    assert top.matches["제목"] and top.matches["연도"]
    assert top.url == "https://doi.org/10.1016/j.dcn.2026.101" or top.url.lower().endswith("dcn.2026.101")
    assert not notes


def test_llm_clues_and_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_mod, "CACHE_DIR", tmp_path)
    reply = json.dumps({"studies": [{"title_en": None, "journal_en": "Nature Communications", "year": 2026,
                                     "authors": [], "keywords_en": ["puberty", "menopause", "grey matter"], "doi": None}]})
    calls = []
    llm = LLMChecker("gemini", call=lambda *a: calls.append(1) or reply)
    clues, _, _ = P.find_candidates("기사 본문", llm=llm, get=lambda u, timeout=12: {})
    assert clues[0].journal_en == "Nature Communications" and clues[0].via == "llm"
    P.find_candidates("기사 본문", llm=llm, get=lambda u, timeout=12: {})
    assert len(calls) == 1                       # 같은 기사는 캐시

    def boom(*a):
        raise RuntimeError("no key")
    _, _, notes = P.find_candidates(ARTICLE, llm=LLMChecker("gemini", call=boom, retries=0), get=fake_get)
    assert any("영문 표기만" in n for n in notes)


def test_no_clues():
    clues, cands, notes = P.find_candidates("커피를 마시면 좋다는 연구가 있다.", get=fake_get)
    assert not clues and not cands and "unidentified" in notes[0]


def test_never_says_identical():
    _, cands, _ = P.find_candidates(ARTICLE, get=fake_get)
    assert all("일치" in c.summary for c in cands)   # '동일 연구' 같은 확정 표현을 만들지 않음
