"""[실험 기능] LLM 판정: 기사 전체를 LLM에 보여주고 문장 라벨과 빠진 정보 체크를 JSON으로 받는다.

규칙(정규식)은 한 문장 안의 단어만 보지만, LLM은 기사 전체 맥락(제목, 인용, 다른 문장의 '생쥐' 등)을 본다.
같은 정답(eval/labels_*)으로 규칙 기반과 나란히 채점해 비교하는 것이 목적이다.

백엔드 (외부 패키지 없이 HTTP로 호출)
  gemini : Google AI Studio API.  환경변수 GEMINI_API_KEY 필요
  ollama : 내 컴퓨터에서 돌리는 로컬 모델 (https://ollama.com).  키 필요 없음

같은 기사·같은 모델·같은 프롬프트면 결과를 .cache/llm/ 에 저장해 두고 다시 호출하지 않는다 (재현성 + 무료 한도 절약).
"""

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from . import labels as L
from .rules import load_rules

PROMPT_VERSION = "v3"  # 기본 프롬프트. v2(옛 라벨 체계)도 prompt="v2" 로 그대로 쓸 수 있다
V2_CHECK_IDS = ["sample", "source", "design", "effect", "pvalue", "replication"]
DEFAULT_MODELS = {"gemini": "gemini-4-hydrogen", "ollama": "qwen2.5:7b"}
CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache" / "llm"
YES, NO, NA = "있음", "없음", "해당없음"

LEAP = ("leap", "측정하지 않은 것으로 비약", "연구가 측정하지 않은 원인·기전·기능·효과로 넘어간다. (예: 측정하지 않은 호르몬 기전, 측정하지 않은 노출을 원인으로 설명, 측정하지 않은 적응 기능)")

RULES_TEXT = """판단 원칙
1. 연구 결과를 정확히 전한 문장은 표시하지 않는다. (예: "위험이 26% 높았다", "연관성이 있었다")
2. 한계를 밝히거나 비판하는 문장은 표시하지 않는다. (예: "인과관계가 입증된 것은 아니다")
3. 제목·소제목·부제도 문장으로 보고 판단한다. 관찰 연구를 "먹었더니 ~낮아", "~을 높여", "~이 원인"처럼 쓰면 causal.
4. 취재원 인용문도 기사가 검증 없이 옮겼으면 표시한다.
5. 연구에서 측정하지 않은 원인·효과·기능을 끌어오면 "~수 있다", "가능성" 같은 조심스러운 표현이어도 표시한다.
   이미 측정한 결과를 조심스럽게 해석한 것은 표시하지 않는다.
6. animal: 동물·세포 실험이라는 사실이 다른 문장에만 있어도, 이 문장이 그 결과를 사람(우리 몸 등)이나 일반적인 사실처럼 말하면 표시한다.
   생쥐 결과를 "생쥐에서"라고 정확히 전한 문장은 표시하지 않는다.
7. 일반적인 건강 상식(수면 위생 등)이나 불면증·질환 자체를 관리하라는 권고는 advice로 보지 않는다.
   이 기사의 관찰 연구를 근거로 특정 행동을 권하면 advice.
8. 광고, 저작권 문구, 기자 이메일, 퀴즈 등 본문이 아닌 줄은 표시하지 않는다.
9. 확신이 없으면 표시하지 않는다.
10. causal과 leap 구분:
   - causal: 연구가 실제로 본 두 가지(노출과 결과) 사이의 관련성을 원인·결과로 말할 때. 대조군 없는 결과를 효과가 입증된 것처럼 말할 때.
   - leap: 연구가 측정하지 않은 원인·기전·기능·효과를 끌어올 때.
   한 문장에는 둘 중 더 맞는 하나만 붙인다."""

CHECKS_TEXT = """빠진 정보 체크 (기사 전체 기준, 값은 "있음" / "없음" / "해당없음" 중 하나)
- sample: 표본 수(몇 명, 몇 마리)가 나오는가. 연구를 인용하지 않는 기사면 해당없음.
- source: 연구 출처(연구진·기관 또는 학술지·학회)가 나오는가. 연구를 인용하지 않으면 해당없음.
- design: 연구 설계(무작위 임상시험, 추적 관찰, 단면, 환자-대조군, 메타분석, 동물 실험 등)가 나오는가. 연구를 인용하지 않으면 해당없음.
- effect: "유의하다/유의미하다"처럼 통계적 유의성을 주장하는 기사에서만 판단. 차이의 크기(%, 배, 점수 차, 신뢰구간 등)가 나오면 있음.
  유의성 주장이 없으면 해당없음. ("통계적으로 보정했다"는 유의성 주장이 아니다.)
- pvalue: effect와 같은 조건에서만 판단. p값이나 유의수준이 숫자로 나오면 있음.
- replication: 다른 연구·기존 연구와의 비교(일치든 상반이든), 후속·추가 연구나 임상 검증이 필요하다는 언급이 있으면 있음. 연구를 인용하지 않으면 해당없음."""

OUTPUT_TEXT = """출력은 JSON 하나만. 설명 문장이나 코드블록 표시 없이.
{"sentences": [{"no": 문장번호, "labels": ["causal"], "reason": "한 줄 이유"}],
 "checks": {"sample": "있음", "source": "있음", "design": "없음", "effect": "해당없음", "pvalue": "해당없음", "replication": "있음"}}
sentences 에는 라벨이 하나 이상인 문장만 넣는다. 라벨은 위 목록의 id만 쓴다."""


class LLMError(Exception):
    pass


@dataclass
class LLMResult:
    labels: dict = field(default_factory=dict)    # {문장 번호(1부터): {라벨 id}}  (v3: scope:animal_to_human 처럼 하위 유형 포함 가능)
    reasons: dict = field(default_factory=dict)   # {문장 번호: 이유}
    checks: dict = field(default_factory=dict)    # {체크 id: 있음/없음/해당없음}
    limitations: list = field(default_factory=list)  # v3: [{"title", "detail", "status", "sentences"}]
    cached: bool = False


def build_prompt(sentences, rules=None):
    """(시스템 지시문, 사용자 메시지)"""
    rules = rules or load_rules()
    pats = [(p.id, p.name, p.why) for p in rules.patterns] + [LEAP]
    lines = ["너는 한국어 건강·과학 뉴스의 추론 문제를 표시하는 검토자다. 기사가 참인지는 판단하지 않는다.",
             "", "라벨 목록 (id: 이름 — 설명)"]
    lines += [f"- {pid}: {name} — {why}" for pid, name, why in pats]
    system = "\n".join(lines + ["", RULES_TEXT, "", CHECKS_TEXT, "", OUTPUT_TEXT])
    user = "기사 (문장 번호: 문장)\n" + "\n".join(f"{i}: {s}" for i, s in enumerate(sentences, 1))
    return system, user


# ── v3 (2026-11-25 기획안: 7개 라벨 + 8개 기사 체크 + 독자 주의사항) ─────────────
V3_INTRO = ("너는 한국어 과학·의학·건강 뉴스에서 '기사 속 주장'과 '그것을 뒷받침하는 연구 근거' 사이의 간극을 찾는 검토자다.\n"
            "기사가 참인지 거짓인지 판정하지 않는다. 근거체크는 판정기가 아니라 독자가 스스로 확인하도록 돕는 출발점이다.")

V3_LABEL_NOTES = {
    "causal": "'높게 나타났다', '관련이 있었다'처럼 연관성을 그대로 전한 문장은 해당하지 않는다. 연구 설계와 문맥을 함께 본다. 무작위 대조시험이라도 실제로 검증한 범위를 넘는 인과 해석은 해당한다.",
    "leap": "현재 연구에서 측정하지 않은 원인·기전·기능·효과를 끌어올 때. 기존 연구에서 확인된 내용을 배경 설명으로 소개하는 것은 해당하지 않는다(출처가 없으면 vague 검토). 현재 연구 결과, 기존 연구, 연구진의 가설, 기자의 해석을 구분한다.",
    "scope": "반드시 하위 유형을 붙여 'scope:하위유형'으로 쓴다. 하위 유형: " + ", ".join(f"{k}({v})" for k, v in L.SCOPE_SUBTYPES.items()) + ". 동물실험이 등장했다는 이유만으로 붙이지 않는다. 동물실험임을 밝히고 사람에게 바로 적용할 수 없다고 설명했다면 붙이지 않는다.",
    "certainty": "'확인됐다', '밝혀졌다' 같은 단어만으로 붙이지 않는다. 연구 단계(동물·예비·소규모·관찰)와 표현의 강도를 비교한다. 예: 대조군 없는 예비 연구로 '효과를 입증', 동물실험으로 '치료 효과 확인'. 또 선행 연구와의 비교 근거 없이 '세계 최초', '독보적', '이전에 없었다' 같은 최초·유일성을 주장하면 해당한다(비교 근거를 함께 제시했으면 해당하지 않음).",
    "vague": "앞뒤 문장이나 기사 다른 부분에서 연구가 충분히 식별되면 붙이지 않는다.",
    "advice": "연구 결과가 뒷받침하는 범위를 넘어선 건강 행동, 생활 습관, 의료 현장, 정책 권고에만 붙인다(예: 측정하지 않은 원인을 근거로 '근본 대책'을 권함). 일반적인 건강 상식, 질환 자체를 관리하라는 통상적 권고, 연구 결과에 직접 근거한 일반적 임상 권고(예: 내성이 의심되면 검사로 확인)는 해당하지 않는다. 권고가 옳은지 판정하지 않고, 연구 결과에서 권고로 넘어가는 지점만 표시한다.",
    "naturalistic": "진화론적 설명 자체가 문제는 아니다. 구체적 근거 없이 행동을 본질적으로 정해진 것처럼 설명할 때만 붙인다.",
}

V3_RULES = """판단 원칙
1. 문제가 없는 문장은 억지로 표시하지 않는다. 확신이 없으면 표시하지 않는다.
2. 연구 결과를 정확히 전한 문장, 한계를 밝히거나 비판하는 문장은 표시하지 않는다.
3. 제목·소제목·부제도 문장으로 보고 판단한다.
4. 취재원 인용문도 기사가 검증 없이 옮겼으면 표시한다.
5. 측정하지 않은 원인·효과·기능을 끌어오면 "~수 있다", "가능성" 같은 조심스러운 표현이어도 표시한다. 이미 측정한 결과를 조심스럽게 해석한 것은 표시하지 않는다.
6. 한 문장에 서로 독립적인 문제가 둘 이상이면 여러 라벨을 붙인다(예: causal과 advice). 같은 문제를 두 라벨로 중복해서 붙이지 않는다.
7. 광고, 저작권 문구, 기자 이메일, 퀴즈, 관련 기사 목록, 저작권 문구 뒤에 이어지는 다른 기사 내용은 표시하지 않는다."""

V3_CHECKS = """기사 단위 근거 정보 (문장 라벨과 독립적으로, 기사 전체 기준. 값은 "있음" / "없음" / "해당없음")
"없음"은 '기사에 적혀 있지 않다'는 뜻이다. 원래 연구에 그 정보가 없다는 뜻이 아니다. 원문 연구를 추정하지 않는다.
연구를 인용하지 않는 기사(통계 발표, 행사 소식 등)는 모두 해당없음.
- sample: 연구 대상과 표본 수(몇 명, 몇 마리)
- source: 연구 출처(연구진·기관, 학술지·학회)
- design: 연구 설계(무작위 대조시험, 추적 관찰, 단면 설문, 환자-대조군, 메타분석, 동물실험 등)
- effect: 결과의 크기(%, 배, 점수 차, 위험비 등). "유의하다/유의미하다"는 주장이 있을 때만 판단, 없으면 해당없음. ("통계적으로 보정했다"는 유의성 주장이 아니다.)
- pvalue: p값이나 유의수준 숫자. effect와 같은 조건에서만 판단.
- ci: 신뢰구간. effect와 같은 조건에서만 판단.
- replication: 다른 연구·기존 연구와의 비교(일치든 상반이든), 후속·추가 연구나 임상 검증이 필요하다는 언급
- limitations: 연구의 한계나 해석상 주의점(관찰 연구라 인과 아님, 동물실험 단계, 작은 표본 등)을 기사가 직접 밝혔는가. 기사에 없는 설계상 주의사항만 있으면 없음."""

V3_LIMITS = """독자 주의사항 (limitations): 독자가 이 연구를 해석할 때 놓치기 쉬운 한계·적용 범위를 최대 4개.
- status "article_disclosed": 기사에 이미 적힌 한계. 기사가 밝혔어도 독자가 놓치기 쉬우니 다시 짚는다. sentences 에 해당 문장 번호.
- status "check_added": 기사에 없지만 기사에 나온 연구 설계에 비추어 일반적으로 주의할 점(예: 관찰 연구는 인과를 말할 수 없음). 원문 연구에 대한 사실을 지어내지 않는다.
- 기사를 비판하는 말투가 아니라 독자에게 알려주는 말투로 쓴다. 연구를 인용하지 않는 기사면 빈 목록."""

V3_OUTPUT = """출력은 JSON 하나만. 설명 문장이나 코드블록 표시 없이.
{"sentences": [{"no": 문장번호, "labels": ["causal", "scope:animal_to_human"], "reason": "한 줄 이유"}],
 "checks": {"sample": "있음", "source": "있음", "design": "있음", "effect": "해당없음", "pvalue": "해당없음", "ci": "해당없음", "replication": "없음", "limitations": "있음"},
 "limitations": [{"title": "동물실험 단계의 연구예요", "detail": "사람에게 같은 효과가 나타나는지는 확인되지 않았어요.", "status": "article_disclosed", "sentences": [7]}]}
sentences 에는 라벨이 하나 이상인 문장만 넣는다. 라벨은 위 목록의 id만 쓴다."""


def build_prompt_v3(sentences):
    lines = [V3_INTRO, "", "라벨 목록 (id: 이름 — 설명 / 주의)"]
    for lid, (name, _c, why, _q) in L.LABELS.items():
        lines.append(f"- {lid}: {name} — {why} / {V3_LABEL_NOTES[lid]}")
    system = "\n".join(lines + ["", V3_RULES, "", V3_CHECKS, "", V3_LIMITS, "", V3_OUTPUT])
    user = "기사 (문장 번호: 문장)\n" + "\n".join(f"{i}: {s}" for i, s in enumerate(sentences, 1))
    return system, user


# ── v0: "그냥 LLM에 물어보기" 기준선 (평가 비교 전용, 동결) ──────────────
# 근거체크 기준(GUIDE·라벨 정의·체크 목록) 없이, 보통 사람이 챗봇에 묻듯 한 줄로만 지시한다.
# 채점에 필요한 최소한의 출력 형식(JSON)만 정해 준다. 라벨 종류는 묻지 않으므로 "문장 표시 여부"만 채점한다.
V0_FLAG = "flag"
V0_SYSTEM = """다음은 한국어 건강·과학 뉴스 기사야. 과학적으로 문제가 있거나 독자가 오해할 수 있는 문장을 골라 줘.
출력은 JSON 하나만. 설명 문장이나 코드블록 표시 없이.
{"sentences": [{"no": 문장번호, "reason": "한 줄 이유"}]}
문제가 있는 문장이 없으면 빈 목록."""


def build_prompt_v0(sentences):
    user = "기사 (문장 번호: 문장)\n" + "\n".join(f"{i}: {s}" for i, s in enumerate(sentences, 1))
    return V0_SYSTEM, user


def parse_response_v0(text, n_sentences):
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise LLMError("응답에서 JSON을 찾지 못했어요: " + text[:200])
    try:
        data = json.loads(m.group())
    except json.JSONDecodeError as e:
        raise LLMError(f"JSON 해석 실패: {e}") from e
    res = LLMResult()
    for item in data.get("sentences") or []:
        try:
            no = int(item.get("no"))
        except (TypeError, ValueError, AttributeError):
            continue
        if 1 <= no <= n_sentences:
            res.labels[no] = {V0_FLAG}
            res.reasons[no] = str(item.get("reason", ""))
    return res


def _label_ok(tok, label_ids):
    if tok in label_ids:
        return True
    head, _, sub = tok.partition(":")   # v3: scope:animal_to_human
    return head == "scope" and "scope" in label_ids and sub in L.SCOPE_SUBTYPES


def parse_response(text, n_sentences, label_ids, check_ids):
    """LLM 응답 문자열 → LLMResult. 형식이 조금 어긋나도 쓸 수 있는 부분은 살린다."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise LLMError("응답에서 JSON을 찾지 못했어요: " + text[:200])
    try:
        data = json.loads(m.group())
    except json.JSONDecodeError as e:
        raise LLMError(f"JSON 해석 실패: {e}") from e
    res = LLMResult()
    for item in data.get("sentences") or []:
        try:
            no = int(item.get("no"))
        except (TypeError, ValueError):
            continue
        labels = {str(x).strip() for x in (item.get("labels") or [])}
        labels = {t for t in labels if _label_ok(t, label_ids)}
        if 1 <= no <= n_sentences and labels:
            res.labels.setdefault(no, set()).update(labels)
            res.reasons[no] = str(item.get("reason", ""))
    for cid in check_ids:
        v = str((data.get("checks") or {}).get(cid, NA)).strip()
        res.checks[cid] = v if v in (YES, NO, NA) else NA
    for item in data.get("limitations") or []:
        if not isinstance(item, dict) or not item.get("title"):
            continue
        status = item.get("status") if item.get("status") in ("article_disclosed", "check_added") else "check_added"
        nos = [int(n) for n in (item.get("sentences") or []) if str(n).isdigit() and 1 <= int(n) <= n_sentences]
        res.limitations.append({"title": str(item["title"]), "detail": str(item.get("detail", "")),
                                "status": status, "sentences": nos})
    return res


def _post_json(url, body, headers, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json", **headers})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def call_gemini(system, user, model, timeout=180):
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise LLMError("GEMINI_API_KEY 환경변수가 없어요. README의 'LLM 판정' 절을 참고해 키를 설정해 주세요.")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = {"systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"temperature": 0, "responseMimeType": "application/json"}}
    data = _post_json(url, body, {"x-goog-api-key": key}, timeout)
    try:
        parts = data["candidates"][0]["content"]["parts"]
    except (KeyError, IndexError) as e:
        raise LLMError("Gemini 응답 형식이 예상과 달라요: " + json.dumps(data, ensure_ascii=False)[:300]) from e
    return "".join(p.get("text", "") for p in parts if not p.get("thought"))


def call_ollama(system, user, model, timeout=900):
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    body = {"model": model, "stream": False, "format": "json", "options": {"temperature": 0},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    try:
        data = _post_json(host + "/api/chat", body, {}, timeout)
    except urllib.error.URLError as e:
        raise LLMError(f"Ollama에 연결하지 못했어요 ({host}). Ollama 앱이 켜져 있는지 확인해 주세요.") from e
    return data["message"]["content"]


BACKENDS = {"gemini": call_gemini, "ollama": call_ollama}


class LLMChecker:
    """
    checker = LLMChecker("gemini")
    result = checker.analyze(["문장1", "문장2", ...])
    result.labels → {2: {"causal"}}, result.checks → {"sample": "있음", ...}

    call: 테스트용으로 (system, user, model) → 응답 문자열 함수를 직접 넣을 수 있다.
    """

    def __init__(self, backend="gemini", model=None, rules=None, cache=True, call=None,
                 retries=4, wait=30, prompt=PROMPT_VERSION):
        if call is None and backend not in BACKENDS:
            raise LLMError(f"알 수 없는 백엔드: {backend} (가능: {', '.join(BACKENDS)})")
        self.backend = backend
        self.model = model or DEFAULT_MODELS.get(backend, "")
        self.model_name = f"{backend}:{self.model}"
        self.rules = rules or load_rules()
        self.cache = cache
        self.call = call or BACKENDS[backend]
        self.retries, self.wait = retries, wait
        if prompt not in ("v0", "v2", "v3"):
            raise LLMError(f"알 수 없는 프롬프트 버전: {prompt} (가능: v0, v2, v3)")
        self.prompt = prompt
        if prompt == "v0":   # 기준 없이 그냥 묻기. 라벨·체크 없음
            self.label_ids, self.check_ids = [V0_FLAG], []
        elif prompt == "v2":   # 옛 라벨 체계 (동결). 비교용
            self.label_ids = [p.id for p in self.rules.patterns] + ["leap"]
            self.check_ids = list(V2_CHECK_IDS)
        else:
            self.label_ids = list(L.LABELS)
            self.check_ids = list(L.CHECK_IDS)

    def _cache_path(self, system, user):
        h = hashlib.sha256(f"{self.prompt}|{self.model_name}|{system}|{user}".encode("utf-8")).hexdigest()[:20]
        return CACHE_DIR / f"{self.backend}_{h}.json"

    def _ask(self, system, user):
        for attempt in range(self.retries + 1):
            try:
                return self.call(system, user, self.model)
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", "replace")[:300]
                if e.code in (429, 500, 503) and attempt < self.retries:
                    w = self.wait * (attempt + 1)           # 무료 한도·일시 오류 → 기다렸다 다시
                    print(f"    (오류 {e.code}: {w}초 기다렸다 다시 시도 {attempt + 1}/{self.retries})", flush=True)
                    time.sleep(w)
                    continue
                if e.code == 429:
                    raise LLMError("무료 사용 한도를 넘었어요. 잠시 뒤(또는 내일) 다시 실행하면 이어서 진행돼요. " + detail) from e
                raise LLMError(f"API 오류 {e.code}: {detail}") from e

    def ask_json(self, system, user, tag="extra"):
        """판정과 별개인 보조 질문 (예: 원문 연구 단서 추출). 판정 프롬프트·캐시와 섞이지 않게 tag로 구분."""
        h = hashlib.sha256(f"{tag}|{self.model_name}|{system}|{user}".encode("utf-8")).hexdigest()[:20]
        path = CACHE_DIR / f"{tag}_{self.backend}_{h}.json"
        if self.cache and path.exists():
            return path.read_text(encoding="utf-8")
        text = self._ask(system, user)
        if self.cache:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        return text

    def analyze(self, sentences):
        if self.prompt == "v0":
            system, user = build_prompt_v0(sentences)
        elif self.prompt == "v2":
            system, user = build_prompt(sentences, self.rules)
        else:
            system, user = build_prompt_v3(sentences)
        path = self._cache_path(system, user)
        if self.cache and path.exists():
            text, cached = path.read_text(encoding="utf-8"), True
        else:
            text, cached = self._ask(system, user), False
        if self.prompt == "v0":
            res = parse_response_v0(text, len(sentences))
        else:
            res = parse_response(text, len(sentences), self.label_ids, self.check_ids)
        if self.cache and not cached:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        res.cached = cached
        return res
