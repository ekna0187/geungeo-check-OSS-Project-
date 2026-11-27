"""LLM 판정: 실제 API 없이 가짜 응답으로 프롬프트·파싱·캐시·평가 연결을 검사"""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "eval"))
from geungeo import llm as llm_mod  # noqa: E402
from geungeo.llm import LLMChecker, LLMError, build_prompt, parse_response  # noqa: E402

SENTS = ["연구진은 성인 500명을 10년간 추적 관찰했다.", "커피가 치매를 막아준다.", "윤은숙 기자"]
CHECK_IDS = ["sample", "source", "design", "effect", "pvalue", "replication"]


def fake_reply(*_):
    return json.dumps({"sentences": [{"no": 2, "labels": ["causal", "없는라벨"], "reason": "관찰 연구를 인과로"},
                                     {"no": 99, "labels": ["vague"]}],
                       "checks": {"sample": "있음", "source": "없음", "design": "있음", "effect": "모름"}},
                      ensure_ascii=False)


def test_prompt_numbers_sentences_and_lists_labels():
    system, user = build_prompt(SENTS)
    assert "2: 커피가 치매를 막아준다." in user
    for pid in ["causal", "animal", "advice", "vague", "leap"]:
        assert f"- {pid}:" in system


def test_parse_keeps_valid_parts_only():
    res = parse_response("```json\n" + fake_reply() + "\n```", len(SENTS),
                         ["causal", "vague", "leap"], CHECK_IDS)
    assert res.labels == {2: {"causal"}}          # 없는 라벨·범위 밖 번호는 버림
    assert res.checks["sample"] == "있음"
    assert res.checks["effect"] == "해당없음"      # 잘못된 값 → 해당없음
    assert res.checks["pvalue"] == "해당없음"      # 빠진 값 → 해당없음


def test_parse_rejects_non_json():
    with pytest.raises(LLMError):
        parse_response("죄송하지만 판단할 수 없습니다", 3, ["causal"], CHECK_IDS)


def test_checker_uses_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_mod, "CACHE_DIR", tmp_path)
    calls = []

    def call(system, user, model):
        calls.append(model)
        return fake_reply()

    c = LLMChecker("gemini", call=call)
    first, second = c.analyze(SENTS), c.analyze(SENTS)
    assert first.labels == second.labels == {2: {"causal"}}
    assert (first.cached, second.cached) == (False, True)
    assert len(calls) == 1


def test_missing_key_message(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        llm_mod.call_gemini("s", "u", "m")


def test_evaluate_llm_mode(tmp_path, monkeypatch):
    import evaluate
    monkeypatch.setattr(llm_mod, "CACHE_DIR", tmp_path)
    rows = [{"article": "a1", "no": str(i), "sentence": s, "gold": set()} for i, s in enumerate(SENTS, 1)]
    rows[1]["gold"] = {"causal"}
    checks = evaluate.predict_llm(rows, LLMChecker("gemini", call=fake_reply))
    assert rows[1]["pred"] == {"causal"} and rows[0]["pred"] == set()
    res = evaluate.eval_sentences(rows, ["causal"])
    assert res["causal"]["TP"] == 1 and res["causal"]["FP"] == 0
    assert checks["a1"]["source"] == "없음"


def test_analyze_llm_builds_report(tmp_path, monkeypatch):
    from geungeo.analyzer import analyze_llm
    monkeypatch.setattr(llm_mod, "CACHE_DIR", tmp_path)
    text = "\n".join(SENTS)
    rep = analyze_llm(text, LLMChecker("gemini", call=fake_reply))
    assert rep.engine == "llm:gemini:gemini-4-hydrogen"
    assert [f.pattern_id for f in rep.sentences[1].findings] == ["causal"]
    assert "LLM이 본 이유" in rep.sentences[1].findings[0].why
    assert {c.id: c.present for c in rep.checks} == {"sample": True, "source": False, "design": True}


# ── 라벨 체계 v3 ────────────────────────────────────────────────────
def test_label_migration():
    from geungeo import labels as L
    assert L.normalize("animal;causal") == {"scope", "causal"}
    assert L.normalize("justso, overgeneral") == {"naturalistic", "scope"}
    assert L.normalize("scope:animal_to_human") == {"scope"}
    assert L.migrate_cell("animal;justso;naturalistic") == "scope:animal_to_human;naturalistic"
    assert L.unknown("causl") == {"causl"}
    assert "동물실험" in L.info("scope:animal_to_human")[0]


def test_v3_prompt_and_parse(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_mod, "CACHE_DIR", tmp_path)
    reply = json.dumps({"sentences": [{"no": 2, "labels": ["scope:animal_to_human", "certainty", "scope:엉뚱"], "reason": "r"}],
                        "checks": {"sample": "없음", "ci": "해당없음", "limitations": "있음"},
                        "limitations": [{"title": "동물실험 단계", "detail": "d", "status": "article_disclosed", "sentences": [1, 99]},
                                        {"title": "t2", "status": "이상한값"}]}, ensure_ascii=False)
    c = LLMChecker("gemini", call=lambda *a: reply)
    assert c.prompt == "v3" and "limitations" in c.check_ids
    system, _ = llm_mod.build_prompt_v3(SENTS)
    for lid in ["causal", "leap", "scope", "certainty", "vague", "advice", "naturalistic"]:
        assert f"- {lid}:" in system
    res = c.analyze(SENTS)
    assert res.labels == {2: {"scope:animal_to_human", "certainty"}}
    assert res.checks["limitations"] == "있음" and res.checks["ci"] == "해당없음"
    assert res.limitations[0]["sentences"] == [1] and res.limitations[1]["status"] == "check_added"


def test_v2_prompt_still_available():
    c = LLMChecker("gemini", call=fake_reply, prompt="v2")
    assert "animal" in c.label_ids and "ci" not in c.check_ids


def test_v0_baseline_prompt_has_no_guide(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_mod, "CACHE_DIR", tmp_path)
    system, user = llm_mod.build_prompt_v0(SENTS)
    assert "causal" not in system and "라벨" not in system and "2: 커피가" in user
    reply = lambda *_: json.dumps({"sentences": [{"no": 2, "reason": "인과 단정"}, {"no": 99}, "x"]})  # noqa: E731
    c = LLMChecker("gemini", call=reply, prompt="v0")
    res = c.analyze(SENTS)
    assert res.labels == {2: {"flag"}} and res.checks == {} and res.reasons[2] == "인과 단정"


def test_evaluate_v0_scores_sentence_level_only(tmp_path, monkeypatch):
    import evaluate
    monkeypatch.setattr(llm_mod, "CACHE_DIR", tmp_path)
    reply = lambda *_: json.dumps({"sentences": [{"no": 2, "reason": "r"}, {"no": 3, "reason": "r"}]})  # noqa: E731
    rows = [{"article": "a1", "no": str(i), "sentence": s, "gold": set()} for i, s in enumerate(SENTS, 1)]
    rows[1]["gold"] = {"causal"}
    checks = evaluate.predict_llm(rows, LLMChecker("gemini", call=reply, prompt="v0"))
    res = evaluate.eval_sentences(rows, ["causal"])
    assert res["(문장 표시 여부)"]["TP"] == 1 and res["(문장 표시 여부)"]["FP"] == 1
    assert checks["a1"] == {}


def test_v0_cache_separate_from_v3(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_mod, "CACHE_DIR", tmp_path)
    a = LLMChecker("gemini", call=fake_reply, prompt="v0")
    b = LLMChecker("gemini", call=fake_reply, prompt="v3")
    s0, u0 = llm_mod.build_prompt_v0(SENTS)
    s3, u3 = llm_mod.build_prompt_v3(SENTS)
    assert a._cache_path(s0, u0) != b._cache_path(s3, u3)
