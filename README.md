# 🔎 근거체크 (geungeo-check)

뉴스 기사에서 **근거가 약한 과학적 추론**을 찾아 짚어주는 오픈소스 도구.
기사가 맞는지 틀린지 판정하지 않고, **독자가 검토해 볼 지점**과 **확인 질문**을 보여준다.

```
원시시대 남성은 사냥을 했기 때문에 지금도 남자가 지도를 더 잘 읽는다.
  → 사후 설명 (진화 이야기)
    확인 질문: 이 진화적 설명은 검증된 가설인가요, 결과를 보고 나중에 붙인 이야기인가요?
```

## 기능

| 기능 | 방식 | 신뢰도 |
|---|---|---|
| **① 빠진 정보 체크** — 연구를 인용한 기사에 표본 수·연구 출처·연구 설계·효과 크기·p값·재현 언급이 있는가 | 규칙 (있다/없다) | 가장 높음 (핵심 기능) |
| **② 추론 패턴 탐지** — 아래 7가지 표현 패턴 | 규칙 (단서 + 예외) | 중간 |
| **③ 문장 사이 비약 검사 (실험)** — “연구 결과 문장 → 결론 문장”이 정말 따라 나오는가 | 사전학습된 한국어 자연어 추론(NLI) 모델 | 평가 중 |

세 기능 모두 `eval/`의 평가 도구로 **실제 기사에서 정밀도·재현율을 재서** 기준에 못 미치면 끄거나 “참고”로 표시합니다.

## 탐지하는 패턴

| 패턴 | 예 | 근거 |
|---|---|---|
| 상관 → 인과 | “걷기가 우울증을 줄인다는 조사 결과” | Sumner et al. (2014) |
| 동물 → 사람 | “생쥐 실험에서 치매 예방 효과” | Sumner et al. (2014) |
| 연구에 없는 조언 | “매일 견과류를 먹어야 한다” | Sumner et al. (2014) |
| 사후 설명 (진화 이야기) | “원시시대부터 ~했기 때문에 지금도” | 대중 과학 담론 비판 |
| 자연주의 오류 | “본능이니까 어쩔 수 없다” | 대중 과학 담론 비판 |
| 과잉 일반화 | “여자는 원래 ~”, “남자라면 누구나 ~” | 대중 과학 담론 비판 |
| 출처 없는 권위 | “연구에 따르면”, “과학적으로 증명” | 과학 보도 점검 기준 |

추가로 두 가지 맥락을 구분한다.
- **취재원 발언:** `“…”고 말했다`처럼 인용된 문장은 탐지하되 “취재원 발언” 표시를 붙인다.
- **비판 맥락:** `‘~라는 속설은 근거가 없다’`처럼 그 주장을 비판하는 문장은 잡지 않는다.

## 실행

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

streamlit run app.py              # 웹 화면 (브라우저가 자동으로 열림)
python -m geungeo --text "여자는 원래 길을 잘 못 찾는다."   # 명령줄
python -m geungeo --url https://...                          # 기사 주소
pytest                            # 패턴 예문 테스트
```

### 실험 기능: 문장 사이 비약 검사 (NLI)

```bash
pip install -r requirements-nli.txt
python scripts/check_nli_labels.py      # 처음 한 번: 모델 다운로드 + 라벨 순서 확인
```
웹 화면 왼쪽의 “🧪 문장 사이 비약 검사”를 켜면 됩니다. 기본 모델은 KLUE-NLI로 학습된 `Huffon/klue-roberta-base-nli`이며 직접 학습은 하지 않습니다.

### 실제 기사로 신뢰도 측정

**기사 고르기 (사람이 고르지 않게)** — 빅카인즈에서 주제별로 검색해 엑셀로 내려받은 뒤:

```bash
python eval/select_from_bigkinds.py food=식단.xlsx brain=뇌.xlsx gender=성별.xlsx sleep=수면.xlsx animal=동물.xlsx
python eval/fetch_articles.py        # 본문 받기 → eval/articles/(개발용 20) + eval/holdout/(평가용 10)
```
- 고르는 규칙: 제목에 주제 단어 + 제목·본문 앞부분에 연구 언급, 의견 글·금융·정책·정치 기사 제외, 제목 중복 제거, 언론사당 최대 2건, 시드 42로 무작위 6건(그중 2건은 평가용).
- 본문을 못 받거나 본문에 연구 언급이 없으면 같은 주제의 예비 기사로 자동 대체하고 `eval/sources.csv`에 기록합니다.
- **규칙은 개발용 기사로만 고치고, 평가용 10건은 마지막에 한 번만 채점합니다.**

```bash
python eval/make_sheet.py eval/articles --out eval/labels_A     # 라벨링 양식 만들기
python eval/evaluate.py eval/labels_A --second eval/labels_B    # 정밀도·재현율·사람 간 일치도
```
### 🧪 LLM 판정 (실험)

규칙(정규식)은 한 문장 안의 단어만 보기 때문에 제목·인용문이나, 다른 문장에 나온 "생쥐" 같은 맥락을 놓칩니다.
LLM에 기사 전체를 보여주고 같은 기준으로 판정하게 한 뒤, **같은 정답으로 규칙 기반과 나란히 채점**합니다.

```bash
# Google AI Studio 무료 키 (https://aistudio.google.com → 🔑 API 키)
setx GEMINI_API_KEY "발급받은 키"          # Windows. 설정 후 터미널을 새로 열기
python eval/evaluate.py eval/labels_A --llm gemini

# 키 없이 내 컴퓨터에서 (https://ollama.com 설치 후: ollama pull qwen2.5:7b)
python eval/evaluate.py eval/labels_A --llm ollama
```
- 프롬프트는 `geungeo/llm.py`에 있고 라벨링 가이드와 같은 기준을 씁니다. 온도 0, 결과는 `.cache/llm/`에 저장해 같은 기사를 다시 묻지 않습니다.
- 키는 환경변수로만 읽고 저장소에 넣지 않습니다. Gemini 무료 등급 요청은 Google 제품 개선에 쓰일 수 있으니 공개 기사에만 사용하세요.
- 결과 파일: `<prefix>_llm_<모델>_results.json`, `_errors.csv` (LLM이 든 이유 포함)

라벨링 방법은 [`eval/GUIDE.md`](eval/GUIDE.md) 참고. 예시: `python eval/evaluate.py eval/sample/labels_A --second eval/sample/labels_B`

## 구조

```
geungeo-check/
├─ patterns.yaml          # 패턴 규칙 + 빠진 정보 체크 + 테스트 예문 (기여는 주로 여기)
├─ app.py                 # Streamlit 웹 화면
├─ geungeo/
│  ├─ rules.py            # patterns.yaml → 정규식 규칙
│  ├─ analyzer.py         # 문장 분리(Kiwi) → 패턴 매칭 → 인용/비판 맥락 표시
│  ├─ nli.py              # [실험] 문장 사이 비약 검사 (NLI 모델)
│  ├─ extract.py          # 기사 URL → 제목·본문 (trafilatura)
│  └─ __main__.py         # 명령줄 실행
├─ eval/                  # 실제 기사 평가: select_from_bigkinds.py, fetch_articles.py, make_sheet.py, evaluate.py, GUIDE.md, sample/
├─ scripts/check_nli_labels.py  # NLI 모델 라벨 순서 확인
├─ tests/                 # 예문·체크·NLI 로직·평가 지표 자동 검사 (68개)
└─ .github/workflows/test.yml  # Push/PR마다 테스트 자동 실행
```

### 동작 원리

1. **본문 추출:** URL이면 trafilatura가 광고·메뉴를 걷어내고 제목과 본문만 가져온다.
2. **문장 분리:** Kiwi 형태소 분석기로 한국어 문장을 나눈다. 따옴표 안 문장도 올바르게 처리한다.
3. **패턴 매칭:** 패턴마다 `all`(단서 묶음, 묶음마다 하나 이상 일치)과 `unless`(있으면 제외)가 있다. 예를 들어 “상관 → 인과”는 *연구 단서*와 *인과 동사*가 모두 있고 *“연관성”, “인과관계는 확인되지 않았다”* 같은 조심스러운 표현이 없을 때만 잡는다.
4. **맥락 표시:** 인용 표현이 있으면 “취재원 발언”, 비판 표현이 있으면 탐지를 건너뛴다.

학습 모델을 쓰지 않는 규칙 기반이라, **어떤 단서 때문에 잡혔는지 항상 설명할 수 있다.** 화면에서도 그 단서를 굵게 표시한다.

## 기여하기

새 패턴이나 단서 표현은 `patterns.yaml`만 고쳐서 Pull Request를 보내면 된다.

1. 패턴의 `all` / `unless`에 정규식을 추가한다.
2. **반드시** `examples.flag`(잡혀야 할 문장)와 `examples.pass`(잡히면 안 될 문장)에 예문을 하나 이상 넣는다. 실제 기사를 복사하지 말고 직접 만든 문장으로 쓴다.
3. `pytest`로 기존 예문이 깨지지 않았는지 확인한다. GitHub Actions가 PR마다 같은 테스트를 돌린다.

## 한계

- 패턴이 있다고 주장이 틀린 것은 아니다. 이 도구는 “검토가 필요한 지점”만 알려준다.
- 규칙에 없는 새로운 표현은 놓친다. 반어나 복잡한 비판 맥락은 잘못 잡을 수 있다.
- 일부 언론사 사이트는 본문 추출이 막혀 있다. 그때는 본문을 붙여 넣는다.
- 분석한 기사 본문은 저장하지 않는다.

## 참고

- Sumner, P. et al. (2014). The association between exaggeration in health related science news and academic press releases. *BMJ*, 349, g7015. https://doi.org/10.1136/bmj.g7015

## 라이선스

MIT
