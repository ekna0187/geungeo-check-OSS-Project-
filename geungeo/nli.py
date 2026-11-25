"""[실험 기능] 문장 사이의 비약을 자연어 추론(NLI) 모델로 검사

아이디어
  기사에서 '연구 결과' 문장(근거)과 '결론' 문장(주장)을 찾아 짝을 짓고,
  "근거가 참이면 주장도 참인가?"를 NLI 모델에 묻는다.
  모델이 '함의(entailment)'라고 보지 않으면 → 근거에서 결론으로 비약이 있다고 표시.

  예) 근거: 생쥐를 대상으로 한 연구에서 커피 성분이 특정 지표에 영향을 보였다.
      주장: 사람도 치매 예방을 위해 매일 커피 세 잔을 마셔야 한다.
      → 함의 아님 → "결론 비약" 표시

학습은 하지 않는다. 한국어 NLI 데이터(KLUE-NLI, KorNLI)로 이미 학습된 공개 모델을 그대로 쓴다.
모델의 라벨 순서가 모델마다 다를 수 있으므로, 처음 쓸 때 scripts/check_nli_labels.py 로 확인한다.

필요 패키지: transformers, torch  (pip install -r requirements-nli.txt)
"""

import re
from dataclasses import dataclass

DEFAULT_MODEL = "Huffon/klue-roberta-base-nli"
# KLUE-NLI 데이터셋의 라벨 번호 순서. 모델 설정에 라벨 이름이 없을 때 이 순서로 가정한다.
DEFAULT_LABEL_ORDER = ["entailment", "neutral", "contradiction"]

EVIDENCE = re.compile(r"연구|실험|조사|분석|연구진|연구팀|결과|확인됐|나타났|보였")
CLAIM = re.compile(r"^(따라서|그러므로|그러니|그래서|결국|즉|이처럼|이는)|셈이다|해야 한다|해야 합니다|(먹|마셔|드셔|피해)야|원래|증명|밝혀졌")
LEAD = re.compile(r"^(따라서|그러므로|그러니까?|그래서|결국|즉|이처럼)\s*,?\s*")


@dataclass
class LeapFinding:
    claim_index: int          # 결론 문장 번호 (문장 목록 기준)
    evidence_indices: list    # 근거로 쓴 문장 번호들
    premise: str
    hypothesis: str
    entail_prob: float        # 모델이 본 '함의' 확률
    label: str                # 가장 높은 라벨


def find_pairs(sentences, window=3):
    """[문장] → [(결론 번호, [근거 번호들])]. 결론 앞 window 문장 안에서 근거 문장을 찾는다."""
    pairs = []
    for i, s in enumerate(sentences):
        if not CLAIM.search(s):
            continue
        ev = [j for j in range(max(0, i - window), i)
              if EVIDENCE.search(sentences[j]) and not CLAIM.search(sentences[j])]
        if ev:
            pairs.append((i, ev[-2:]))   # 가까운 근거 문장 최대 2개
    return pairs


class NLIChecker:
    def __init__(self, model_name=DEFAULT_MODEL, label_order=None, threshold=0.5, classifier=None):
        """classifier: 테스트용. (premise, hypothesis) → {라벨: 확률} 함수를 직접 넣을 수 있다."""
        self.threshold = threshold
        self._classify = classifier
        self.model_name = model_name
        self.label_order = label_order
        if classifier is None:
            self._load()

    def _load(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self._torch = torch
        self.tok = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name).eval()
        names = [self.model.config.id2label[i].lower() for i in range(self.model.config.num_labels)]
        if self.label_order is None:
            # 설정에 의미 있는 이름(entail…)이 있으면 그대로, LABEL_0 같은 이름이면 KLUE 순서로 가정
            meaningful = any(n.startswith(("entail", "neutral", "contra")) for n in names)
            self.label_order = names if meaningful else DEFAULT_LABEL_ORDER[:len(names)]
        self._classify = self._model_classify

    def _model_classify(self, premise, hypothesis):
        enc = self.tok(premise, hypothesis, return_tensors="pt", truncation=True, max_length=256)
        # KLUE-RoBERTa는 문장 구분 임베딩이 1개뿐(type_vocab_size=1)인데, 토크나이저는 두 번째 문장을 1로 표시한다.
        # 그대로 넣으면 "index out of range" 에러가 나므로 이런 모델에서는 이 값을 빼고 넣는다.
        if getattr(self.model.config, "type_vocab_size", 2) <= 1:
            enc.pop("token_type_ids", None)
        with self._torch.no_grad():
            probs = self._torch.softmax(self.model(**enc).logits, dim=-1)[0].tolist()
        return {self.label_order[i]: p for i, p in enumerate(probs)}

    def check(self, sentences):
        """[문장] → [LeapFinding] (함의 확률이 threshold 미만인 결론만)"""
        out = []
        for ci, ev in find_pairs(sentences):
            premise = " ".join(sentences[j] for j in ev)
            hypothesis = LEAD.sub("", sentences[ci])
            probs = self._classify(premise, hypothesis)
            ent = next((p for k, p in probs.items() if k.startswith("entail")), 0.0)
            if ent < self.threshold:
                out.append(LeapFinding(ci, ev, premise, hypothesis, ent, max(probs, key=probs.get)))
        return out
