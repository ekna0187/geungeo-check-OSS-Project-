"""[실험] 원문 연구 후보 찾기 (Level 2의 앞부분)

기사에서 인용한 연구의 단서(영문 제목, 학술지, 연도, 저자, 주제어, DOI)를 뽑고,
무료 학술 DB(Europe PMC, Crossref)에서 후보 논문을 찾아 '어떤 단서가 일치하는지'를 보여준다.

원칙 (기획안 PART 3)
- 비슷하다고 같은 연구로 확정하지 않는다. 결과는 언제나 '후보'이고, 일치한 단서만 표시한다.
- 기사에 없는 서지 정보를 지어내지 않는다 (단서 추출 프롬프트에서 금지, 없으면 null).
- 초록·본문을 옮겨 싣지 않고 서지정보와 링크(DOI)만 보여준다.

단서 추출
- LLM(Gemini)이 있으면 한국어 기사에서 영문 단서를 뽑는다 (버튼을 누를 때만 1회 호출, 결과는 캐시).
- 없으면 정규식으로 기사 속 영문 제목·학술지명·DOI만 뽑는다.
"""

import json
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from difflib import SequenceMatcher

EUROPEPMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
CROSSREF = "https://api.crossref.org/works"
UA = "geungeo-check/0.3 (open-source news evidence checker; https://github.com/ekna0187/geungeo-check-OSS-Project-)"

JOURNAL_WORDS = re.compile(r"Journal|Medicine|Nature|Science|Research|Bulletin|Advances|Letters|Reports|Lancet|"
                           r"BMJ|JAMA|Cell|Neuro|Nutrition|Aging|Health|Clinical|Dementia|Psychiatry|Sleep|"
                           r"Communications|Proceedings|Frontiers|PLOS|eBioMedicine|Metabolism|Gut|Cancer", re.I)

CLUE_SYSTEM = """너는 한국어 건강·과학 뉴스가 인용한 연구를 학술 데이터베이스에서 찾기 위한 단서를 뽑는다.
기사에 적힌 정보만 쓴다. 기사에 없는 제목·저자·DOI·연도를 지어내지 않는다. 모르면 null 또는 빈 목록.
한국어로 적힌 학술지 이름은 실제 영문 이름으로 옮긴다(예: 네이처 커뮤니케이션즈 → Nature Communications).
연구가 여러 개면 기사의 중심 연구부터 최대 2개.
출력은 JSON 하나만:
{"studies": [{"title_en": null, "journal_en": "Nature Communications", "year": 2026,
  "authors": ["Smith"], "institutions_en": ["University of Amsterdam"],
  "keywords_en": ["puberty", "pregnancy", "menopause", "grey matter", "MRI"], "doi": null}]}
keywords_en 은 연구 주제를 나타내는 영어 단어 3~6개."""


@dataclass
class Clue:
    title_en: str = None
    journal_en: str = None
    year: int = None
    authors: list = field(default_factory=list)
    institutions_en: list = field(default_factory=list)
    keywords_en: list = field(default_factory=list)
    doi: str = None
    via: str = "regex"            # regex / llm


@dataclass
class Candidate:
    title: str
    journal: str
    year: int
    authors: str
    doi: str
    url: str
    source: str                   # Europe PMC / Crossref
    matches: dict = field(default_factory=dict)   # 단서 → True/False (None: 비교할 단서 없음)

    @property
    def score(self):
        weights = {"DOI": 5, "제목": 4, "학술지": 2, "연도": 1, "저자": 2, "주제어": 1}
        return sum(weights.get(k, 1) for k, v in self.matches.items() if v)

    @property
    def summary(self):
        known = {k: v for k, v in self.matches.items() if v is not None}
        return f"일치 {sum(known.values())}/{len(known)}" if known else "비교할 단서 없음"


# ── 단서 추출 ────────────────────────────────────────────────────────
DOI_RE = re.compile(r"\b10\.\d{4,9}/[^\s\"'<>)\]]+")
QUOTED_EN = re.compile(r"[‘'\"“(（]\s*([A-Z][A-Za-z0-9 ,:;&\-–’'./]{6,200}?)\s*[’'\"”)）]")
YEAR_RE = re.compile(r"(20[0-3]\d)년")
PUB_CUE = re.compile(r"게재|실렸|실린|발표|공개|출판|온라인판")
# 따옴표 없이 "Developmental Cognitive Neuroscience에 게재됐다"처럼 쓴 학술지명
JOURNAL_AFTER_WORD = re.compile(r"(?:국제\s?학술지|학술지|저널)\s+['‘\"“]?([A-Za-z][A-Za-z&\-]+(?: [A-Za-z&\-]+){0,8}?)['’\"”]?\s*(?:에|\(|,|지)")
JOURNAL_BEFORE_VERB = re.compile(r"([A-Za-z][A-Za-z&:\-]+(?: [A-Za-z&:\-]+){0,8})\s*(?:\)|’|'|”)?\s*(?:에|지에|저널에)\s*(?:\S+\s){0,3}?(?:게재|실렸|실린|발표|공개)")


def clues_from_regex(text):
    c = Clue()
    m = DOI_RE.search(text)
    if m:
        c.doi = m.group().rstrip(".,")
    for seg in QUOTED_EN.findall(text):
        seg = seg.strip(" .,")
        journal_like = bool(JOURNAL_WORDS.search(seg)) and len(seg.split()) <= 8 and ":" not in seg
        if journal_like:
            c.journal_en = c.journal_en or seg      # 학술지 이름처럼 보이면 제목으로 쓰지 않는다
        elif len(seg.split()) >= 5 and not c.title_en:
            c.title_en = seg
    if not c.journal_en:
        for m in list(JOURNAL_AFTER_WORD.finditer(text)) + list(JOURNAL_BEFORE_VERB.finditer(text)):
            if JOURNAL_WORDS.search(m.group(1)):
                c.journal_en = m.group(1).strip()
                break
    # 연도는 '게재·발표'를 말하는 문장에 있을 때만 쓴다 (연구 기간·모집 기간 연도와 헷갈리지 않게)
    for sent in re.split(r"(?<=[.!?다])\s+", text):
        if PUB_CUE.search(sent):
            ys = [int(y) for y in YEAR_RE.findall(sent)]
            if ys:
                c.year = max(ys)
                break
    return [c] if (c.doi or c.title_en or c.journal_en) else []


def clues_from_llm(text, llm):
    """llm: geungeo.llm.LLMChecker. 버튼을 누를 때만 1회 호출하고, 같은 기사는 캐시에서 꺼낸다."""
    raw = llm.ask_json(CLUE_SYSTEM, "기사:\n" + text[:6000], tag="papers")
    m = re.search(r"\{.*\}", raw, re.S)
    data = json.loads(m.group()) if m else {}
    out = []
    for s in (data.get("studies") or [])[:2]:
        if not isinstance(s, dict):
            continue
        try:
            year = int(s.get("year")) if s.get("year") else None
        except (TypeError, ValueError):
            year = None
        out.append(Clue(title_en=s.get("title_en") or None, journal_en=s.get("journal_en") or None, year=year,
                        authors=[a for a in (s.get("authors") or []) if isinstance(a, str)][:5],
                        institutions_en=[a for a in (s.get("institutions_en") or []) if isinstance(a, str)][:3],
                        keywords_en=[k for k in (s.get("keywords_en") or []) if isinstance(k, str)][:6],
                        doi=s.get("doi") or None, via="llm"))
    return out


# ── 검색 ────────────────────────────────────────────────────────────
def _get_json(url, timeout=20, tries=2):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    for i in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except (TimeoutError, OSError):
            if i == tries - 1:
                raise


def _q(s):
    return '"' + s.replace('"', " ") + '"'


def europepmc_query(c):
    if c.doi:
        return f"DOI:{_q(c.doi)}"
    parts = []
    if c.title_en:
        parts.append(f"TITLE:{_q(c.title_en)}")
    else:
        kws = c.keywords_en[:4]
        if kws:
            parts.append("(" + " AND ".join(_q(k) for k in kws) + ")")
        if c.journal_en:
            parts.append(f"JOURNAL:{_q(c.journal_en)}")
        if c.year:
            parts.append(f"PUB_YEAR:[{c.year - 1} TO {c.year}]")
    return " AND ".join(parts)


def search_europepmc(c, get=_get_json, n=5):
    q = europepmc_query(c)
    if not q:
        return []
    url = EUROPEPMC + "?" + urllib.parse.urlencode({"query": q, "format": "json", "pageSize": n, "resultType": "lite"})
    out = []
    for r in (get(url).get("resultList") or {}).get("result", []):
        doi = r.get("doi")
        out.append(Candidate(title=r.get("title", "").strip(), journal=r.get("journalTitle", ""),
                             year=int(r["pubYear"]) if str(r.get("pubYear", "")).isdigit() else None,
                             authors=r.get("authorString", ""), doi=doi,
                             url=f"https://doi.org/{doi}" if doi else f"https://europepmc.org/article/{r.get('source', 'MED')}/{r.get('id', '')}",
                             source="Europe PMC"))
    return out


def search_crossref(c, get=_get_json, n=5):
    if c.doi:
        params = {"filter": f"doi:{c.doi}", "rows": 1}
    else:
        text = c.title_en or " ".join(c.keywords_en[:5] + ([c.journal_en] if c.journal_en else []))
        if not text:
            return []
        params = {"query.bibliographic": text, "rows": n}
        if c.year:
            params["filter"] = f"from-pub-date:{c.year - 1}-01-01"
    params["select"] = "DOI,title,container-title,issued,author"
    url = CROSSREF + "?" + urllib.parse.urlencode(params)
    out = []
    for it in (get(url).get("message") or {}).get("items", []):
        parts = ((it.get("issued") or {}).get("date-parts") or [[None]])[0]
        authors = ", ".join(f"{a.get('family', '')} {a.get('given', '')[:1]}".strip() for a in (it.get("author") or [])[:6])
        doi = it.get("DOI")
        out.append(Candidate(title=(it.get("title") or [""])[0], journal=(it.get("container-title") or [""])[0],
                             year=parts[0] if parts and isinstance(parts[0], int) else None, authors=authors,
                             doi=doi, url=f"https://doi.org/{doi}" if doi else "", source="Crossref"))
    return out


# ── 단서 대조 ────────────────────────────────────────────────────────
def _norm(s):
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def compare(cand, c):
    m = {}
    m["DOI"] = (_norm(cand.doi) == _norm(c.doi)) if (c.doi and cand.doi) else None
    m["제목"] = (SequenceMatcher(None, _norm(cand.title), _norm(c.title_en)).ratio() >= 0.85) if c.title_en else None
    if c.journal_en:
        a, b = _norm(cand.journal), _norm(c.journal_en)
        m["학술지"] = bool(a) and (a == b or a in b or b in a)
    else:
        m["학술지"] = None
    m["연도"] = (cand.year is not None and abs(cand.year - c.year) <= 1) if c.year else None
    if c.authors:
        au = cand.authors.lower()
        m["저자"] = any(x.lower().split()[-1] in au for x in c.authors if x.strip())
    else:
        m["저자"] = None
    if c.keywords_en and not c.title_en:
        t = cand.title.lower()
        m["주제어"] = sum(k.lower() in t for k in c.keywords_en) >= 2
    cand.matches = m
    return cand


def find_candidates(text, llm=None, get=_get_json, limit=5):
    """반환: (단서 목록, 후보 목록, 안내 메시지 목록)"""
    notes = []
    clues = []
    if llm is not None:
        try:
            clues = clues_from_llm(text, llm)
        except Exception as e:          # 키 없음·한도 초과 등 → 정규식으로
            notes.append(f"LLM으로 단서를 뽑지 못해 기사 속 영문 표기만 사용했어요 ({type(e).__name__}).")
    if not clues:
        clues = clues_from_regex(text)
    if not clues:
        return [], [], notes + ["기사에서 연구를 특정할 단서(영문 제목·학술지·DOI)를 찾지 못했어요. (상태: unidentified)"]

    found = {}
    for c in clues:
        for search in (search_europepmc, search_crossref):
            try:
                for cand in search(c, get=get):
                    key = _norm(cand.doi) or _norm(cand.title)
                    cand = compare(cand, c)
                    if key not in found or cand.score > found[key].score:
                        found[key] = cand
            except Exception as e:
                notes.append(f"{search.__name__.replace('search_', '')} 검색 실패: {type(e).__name__}")
    # 비교할 단서가 있었는데 하나도 맞지 않은 후보는 숨긴다
    shown = [x for x in found.values() if x.score > 0 or all(v is None for v in x.matches.values())]
    cands = sorted(shown, key=lambda x: -x.score)[:limit]
    if not cands:
        notes.append("학술 DB에서 후보를 찾지 못했어요. (상태: unavailable)")
    return clues, cands, notes
