"""문장 분리 + 패턴 매칭 + 인용/비판 맥락 표시"""

import re
from collections import Counter
from dataclasses import dataclass, field

from .rules import load_rules

try:
    from kiwipiepy import Kiwi
    _kiwi = Kiwi()
except Exception:          # Kiwi가 없어도 기본 분리기로 동작
    _kiwi = None


@dataclass
class Finding:
    pattern_id: str
    name: str
    color: str
    why: str
    question: str
    source: str
    cues: list               # [(시작, 끝), ...] 문장 안 단서 위치


@dataclass
class SentenceResult:
    text: str
    start: int               # 원문 안 위치
    end: int
    findings: list = field(default_factory=list)
    quoted: bool = False     # 취재원 발언(인용)인가
    critical: bool = False   # 비판하는 맥락이라 탐지를 건너뛰었나
    skipped: list = field(default_factory=list)  # 비판 맥락 때문에 건너뛴 패턴 이름


@dataclass
class CheckResult:
    id: str
    name: str
    present: bool            # 기사에 그 정보가 있는가
    why: str
    question: str


@dataclass
class Report:
    title: str
    sentences: list
    checks: list = field(default_factory=list)   # 검사 대상이 된 체크만 [CheckResult]
    engine: str = "rules"                         # "rules" 또는 "llm:<모델>"
    limitations: list = field(default_factory=list)  # LLM v3: 독자 주의사항 [{"title","detail","status","sentences"}]

    @property
    def missing(self):
        return [c for c in self.checks if not c.present]

    @property
    def flagged(self):
        return [s for s in self.sentences if s.findings]

    def counts(self):
        return Counter(f.name for s in self.sentences for f in s.findings)


def split_sentences(text):
    """원문 → [(문장, 시작, 끝)]. Kiwi가 있으면 Kiwi, 없으면 문장부호 기준."""
    if _kiwi is not None:
        out = []
        for para_start, para in _paragraphs(text):
            for s in _kiwi.split_into_sents(para):
                out.append((s.text, para_start + s.start, para_start + s.end))
        return out
    return [(m.group().strip(), m.start(), m.end())
            for m in re.finditer(r"[^.!?\n]+[.!?]*[”’\"']?", text) if m.group().strip()]


def _paragraphs(text):
    pos = 0
    for line in text.split("\n"):
        if line.strip():
            yield pos, line
        pos += len(line) + 1


LEAP_WHY = ("[실험 기능] 자연어 추론 모델이 보기에, 앞의 연구 결과 문장만으로는 이 결론이 따라 나오지 않아요. "
            "근거: “{premise}” (함의 확률 {prob:.0%})")
LEAP_Q = "앞 문장의 연구 결과가 정말 이 결론까지 뒷받침하나요? 대상·범위·인과가 넓어지지 않았나요?"


def analyze(text, title="", rules=None, nli=None):
    """nli: geungeo.nli.NLIChecker (선택). 주면 문장 사이 비약 검사도 함께 한다."""
    rules = rules or load_rules()
    results = []
    for sent, start, end in split_sentences(text):
        r = SentenceResult(text=sent, start=start, end=end)
        r.quoted = any(q.search(sent) for q in rules.quote)
        r.critical = any(c.search(sent) for c in rules.critical)
        for p in rules.patterns:
            cues = p.match(sent)
            if cues is None:
                continue
            if r.critical:
                r.skipped.append(p.name)
                continue
            r.findings.append(Finding(p.id, p.name, p.color, p.why, p.question, p.source, cues))
        results.append(r)
    if nli is not None:
        for leap in nli.check([r.text for r in results]):
            target = results[leap.claim_index]
            if target.critical:
                continue
            target.findings.append(Finding(
                "leap", "결론 비약 (실험)", "#F6C6B3",
                LEAP_WHY.format(premise=leap.premise, prob=leap.entail_prob), LEAP_Q,
                "자연어 추론(NLI) 모델: " + getattr(nli, "model_name", ""), []))
    checks = check_article(text, rules)
    return Report(title=title, sentences=results, checks=checks)


LLM_LEAP = ("leap", "측정하지 않은 것으로 비약", "#F6C6B3",
            "연구가 측정하지 않은 원인·기전·기능·효과로 넘어갔어요.", LEAP_Q)


def analyze_llm(text, llm, title="", rules=None):
    """[정확도 높이기] LLM이 기사 전체를 읽고 판단한 결과를 Report로 만든다.
    llm: geungeo.llm.LLMChecker.  키가 없거나 한도 초과면 LLMError가 난다 (호출한 쪽에서 규칙 기반으로 대체)."""
    from .llm import NA, YES
    rules = rules or load_rules()
    sents = split_sentences(text)
    res = llm.analyze([t for t, _, _ in sents])
    pats = {p.id: (p.id, p.name, p.color, p.why, p.question) for p in rules.patterns}
    pats["leap"] = LLM_LEAP
    results = []
    for i, (sent, start, end) in enumerate(sents, 1):
        r = SentenceResult(text=sent, start=start, end=end)
        r.quoted = any(q.search(sent) for q in rules.quote)
        reason = res.reasons.get(i, "")
        for pid in sorted(res.labels.get(i, ())):
            if getattr(llm, "prompt", "v2") == "v3":
                from . import labels as L
                name, color, why, question = L.info(pid)
                pid_ = L.top(pid)
            else:
                pid_, name, color, why, question = pats[pid]
            if reason:
                why = f"{why}\n\n🤖 **LLM이 본 이유**: {reason}"
            r.findings.append(Finding(pid_, name, color, why, question, "LLM 판정: " + llm.model_name, []))
        results.append(r)
    checks = [CheckResult(c.id, c.name, res.checks.get(c.id) == YES, c.why, c.question)
              for c in rules.checks if res.checks.get(c.id, NA) != NA]
    return Report(title=title, sentences=results, checks=checks, engine="llm:" + llm.model_name,
                  limitations=list(res.limitations))


def check_article(text, rules=None):
    """기사 전체 → 검사 대상이 된 체크 결과 목록"""
    rules = rules or load_rules()
    out = []
    for c in rules.checks:
        state = c.evaluate(text)
        if state is not None:
            out.append(CheckResult(c.id, c.name, state, c.why, c.question))
    return out


def analyze_sentence(sentence, rules=None):
    """문장 하나 → 걸린 패턴 id 집합 (테스트용)"""
    rules = rules or load_rules()
    if any(c.search(sentence) for c in rules.critical):
        return set()
    return {p.id for p in rules.patterns if p.match(sentence) is not None}
