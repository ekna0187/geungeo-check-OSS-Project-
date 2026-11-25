"""라벨 체계 v3 (2026-11-25 기획안) 과 이전 라벨에서의 변환 규칙.

이전 라벨(v1·v2)은 지우지 않는다. 옛 라벨이 적힌 데이터나 옛 모델 출력은 MIGRATION 으로 새 라벨로 바꿔 읽는다.

    옛 라벨        → 새 라벨
    animal        → scope:animal_to_human
    overgeneral   → scope:group_generalization
    justso        → naturalistic
    (causal, leap, advice, vague, naturalistic 은 이름 그대로)

라벨 칸 표기: 여러 개는 쉼표·세미콜론으로 (causal;leap).  scope 는 하위 유형을 콜론으로 붙일 수 있다 (scope:animal_to_human).
채점은 상위 라벨(scope)까지만 본다.
"""

import re
from collections import OrderedDict

SCHEME = "v3"

# id: (이름, 색, 설명, 확인 질문)
LABELS = OrderedDict([
    ("causal", ("인과관계 과장", "#FFE08A",
                "연구에서 관찰한 상관관계나 연관성을 원인과 결과의 관계로 서술했어요.",
                "관찰 연구인가요, 실험(무작위 배정) 연구인가요? 원인과 결과를 말할 수 있는 설계인가요?")),
    ("leap", ("측정 범위를 넘어선 추론", "#F6C6B3",
              "연구가 실제로 측정하거나 검증하지 않은 원인·기전·기능·효과를 끌어왔어요.",
              "이 내용을 이번 연구에서 직접 측정했나요, 아니면 연구진·기자의 해석이나 기존 연구 내용인가요?")),
    ("scope", ("적용 범위의 일반화", "#B9E4C9",
               "특정 대상이나 환경(동물, 일부 표본, 특정 집단)에서 얻은 결과를 다른 대상·환경으로 넓혔어요.",
               "누구를(무엇을) 대상으로 한 연구인가요? 그 결과를 이 대상에게도 그대로 적용할 수 있나요?")),
    ("certainty", ("근거 수준에 비해 확정적인 표현", "#FFD7A8",
                   "연구의 단계·규모·설계에 비해 결과를 지나치게 확정적으로 표현했거나, 비교 근거 없이 '세계 최초'·'독보적' 같은 최초·유일성을 주장했어요.",
                   "이 결과는 어느 단계의 연구인가요? 같은 결과가 다른 연구에서도 확인됐나요?")),
    ("vague", ("연구 출처의 불명확성", "#E6D3F5",
               "어떤 연구인지 확인하기 어려운 표현이에요. (예: '연구에 따르면', '~것으로 알려졌다')",
               "어느 연구진이, 어디에 발표한 연구인가요?")),
    ("advice", ("근거를 넘어선 행동·정책 권고", "#C9D7F8",
                "이 기사의 연구 결과를 근거로 특정 행동이나 정책을 권하고 있어요. 권고가 틀렸다는 뜻은 아니에요.",
                "이 연구가 그 행동(정책)의 효과까지 확인했나요?")),
    ("naturalistic", ("본질주의·근거 부족한 진화 설명", "#D9EAD3",
                      "인간의 본능이나 진화적 특성을 근거 없이 행동의 필연적 이유로 설명했어요.",
                      "그 설명을 뒷받침하는 구체적인 근거가 있나요? 다른 설명은 없나요?")),
])

SCOPE_SUBTYPES = OrderedDict([
    ("animal_to_human", "동물실험 결과를 사람에게"),
    ("sample_to_population", "일부 표본을 전체 인구로"),
    ("group_generalization", "특정 집단의 결과를 다른 집단으로"),
    ("context_transfer", "특정 연구 환경을 다른 환경으로"),
])

MIGRATION = {
    "animal": "scope:animal_to_human",
    "overgeneral": "scope:group_generalization",
    "justso": "naturalistic",
}

# 기사 단위 체크 (v3): 기존 6개 + 신뢰구간, 연구 한계
CHECK_IDS = ["sample", "source", "design", "effect", "pvalue", "ci", "replication", "limitations"]


def tokens(cell):
    """라벨 칸 문자열 → 원래 표기 목록 (하위 유형 포함)"""
    return [t for t in re.split(r"[,;/\s]+", (cell or "").strip()) if t]


def migrate_token(tok):
    """옛 라벨 하나 → 새 표기. 이미 새 라벨이면 그대로."""
    return MIGRATION.get(tok, tok)


def top(tok):
    """scope:animal_to_human → scope"""
    return migrate_token(tok).split(":", 1)[0]


def normalize(labels):
    """라벨 칸 문자열 또는 라벨 집합 → 새 체계의 상위 라벨 집합. 알 수 없는 라벨은 버린다."""
    toks = tokens(labels) if isinstance(labels, str) else list(labels)
    return {top(t) for t in toks} & set(LABELS)


def unknown(labels):
    toks = tokens(labels) if isinstance(labels, str) else list(labels)
    return {t for t in toks if top(t) not in LABELS}


def migrate_cell(cell):
    """옛 라벨 칸 → 새 체계 라벨 칸 (중복 제거, 순서 유지)"""
    out = []
    for t in tokens(cell):
        m = migrate_token(t)
        if m not in out:
            out.append(m)
    return ";".join(out)


def info(label_id):
    """(이름, 색, 설명, 질문). 하위 유형이 붙어 있으면 이름에 덧붙인다."""
    tid = top(label_id)
    name, color, why, q = LABELS[tid]
    sub = migrate_token(label_id).split(":", 1)[1] if ":" in migrate_token(label_id) else ""
    if sub in SCOPE_SUBTYPES:
        name = f"{name} ({SCOPE_SUBTYPES[sub]})"
    return name, color, why, q
