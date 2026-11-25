"""patterns.yaml 읽기 → 정규식으로 컴파일된 규칙 객체"""

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "patterns.yaml"


@dataclass
class Pattern:
    id: str
    name: str
    color: str
    why: str
    question: str
    source: str
    all: list            # [[re.Pattern, ...], ...]  묶음마다 하나 이상 일치해야 함
    unless: list         # [re.Pattern, ...]          하나라도 일치하면 제외
    examples: dict = field(default_factory=dict)

    def match(self, sentence):
        """문장이 이 패턴에 해당하면 [(시작, 끝), ...] 단서 위치를, 아니면 None을 반환"""
        if any(r.search(sentence) for r in self.unless):
            return None
        spans = []
        for group in self.all:
            hits = [m.span() for r in group for m in r.finditer(sentence)]
            if not hits:
                return None
            spans.extend(hits)
        return sorted(spans)


@dataclass
class ArticleCheck:
    """기사 단위 체크: applies_when 이 있는 기사에서 present 표현이 하나도 없으면 "빠진 정보"."""
    id: str
    name: str
    why: str
    question: str
    applies_when: list   # [re.Pattern]
    present: list        # [re.Pattern]
    examples: dict = field(default_factory=dict)

    def evaluate(self, text):
        """None = 검사 대상 아님 / True = 정보 있음 / False = 정보 없음"""
        if not any(r.search(text) for r in self.applies_when):
            return None
        return any(r.search(text) for r in self.present)


@dataclass
class RuleSet:
    patterns: list
    critical: list       # 비판 맥락 표현
    quote: list          # 인용 표현
    checks: list = field(default_factory=list)   # [ArticleCheck]


def _compile(exprs):
    return [re.compile(e) for e in exprs or []]


def load_rules(path=DEFAULT_PATH):
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    patterns = []
    for p in data["patterns"]:
        patterns.append(Pattern(
            id=p["id"], name=p["name"], color=p.get("color", "#EEEEEE"),
            why=p["why"], question=p["question"], source=p.get("source", ""),
            all=[_compile(g) for g in p["all"]],
            unless=_compile(p.get("unless")),
            examples=p.get("examples", {}),
        ))
    checks = [ArticleCheck(
        id=c["id"], name=c["name"], why=c["why"], question=c["question"],
        applies_when=_compile(c["applies_when"]), present=_compile(c["present"]),
        examples=c.get("examples", {}),
    ) for c in data.get("article_checks", [])]
    return RuleSet(
        patterns=patterns,
        critical=_compile(data.get("critical_context")),
        quote=_compile(data.get("quote_markers")),
        checks=checks,
    )
