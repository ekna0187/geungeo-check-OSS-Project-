"""근거체크 웹 화면 (Streamlit)

실행:  streamlit run app.py
"""

import html

import streamlit as st

from geungeo.analyzer import analyze, analyze_llm
from geungeo.extract import ExtractError, fetch_article
from geungeo.rules import load_rules

SAMPLES = {
    "진화심리 · 성별 차이": """남녀의 뇌는 정말 다를까. 최근 연구에 따르면 남성이 공간 지각 능력에서 더 뛰어난 것으로 나타났다.
원시시대 남성은 사냥감을 쫓아 먼 거리를 이동했기 때문에 오늘날에도 길 찾기에 강하다는 것이다. 반면 여성은 열매를 채집하며 주변을 살폈기 때문에 꼼꼼함이 발달했다.
결국 여자는 원래 지도를 잘 못 보는 셈이다. 한 진화심리학자는 “이는 본능이니까 어쩔 수 없다”고 말했다.
생쥐 실험에서는 특정 호르몬이 공간 기억력을 높이는 것으로 확인돼, 치매 치료에도 쓰일 수 있을 전망이다. 전문가들은 매일 견과류를 챙겨 먹어야 기억력을 지킬 수 있다고 조언한다.
다만 ‘남자는 원래 길을 잘 찾는다’는 속설은 근거가 부족하다는 반론도 있다.""",
    "커피와 치매 · 관찰 연구를 인과로": """하루 커피 3잔, 치매 막는다
한 대학병원 연구팀이 성인 2만여 명을 10년간 추적 관찰한 결과, 커피를 하루 3잔 이상 마신 사람은 치매 발생률이 낮았고 그 차이는 통계적으로 유의했다.
연구팀은 커피 속 카페인이 뇌의 염증을 줄였기 때문이라고 설명했다.
따라서 치매를 예방하려면 매일 커피를 3잔씩 마셔야 한다.
이번 연구 결과는 국제학술지에 실렸다.""",
    "버섯 추출물 · 동물 실험을 사람에게": """이 버섯 추출물, 노화 늦춘다
해외 연구진의 실험에서 버섯 추출물을 먹은 생쥐의 수명이 20% 늘어난 것으로 나타났다.
연구에 따르면 이 추출물은 세포의 노화를 되돌리는 효과가 있다.
우리 몸의 노화 시계도 거꾸로 돌릴 수 있다는 뜻이다.
업계는 관련 건강기능식품 출시를 서두르고 있다.""",
    "걷기와 우울감 · 잘 쓴 기사 (비교용)": """걷기와 우울감, 관련 있지만 인과는 아직
한 국립대 연구팀은 성인 3,214명을 5년간 추적 관찰해 하루 걸음 수와 우울 증상의 관계를 분석했다고 밝혔다.
하루 7천 보 이상 걸은 집단은 5천 보 미만 집단보다 우울 증상 점수가 평균 2점 낮았고(95% 신뢰구간 1.1~2.9점), 이 차이는 통계적으로 유의했다(p=0.003).
다만 연구팀은 관찰 연구여서 걷기가 우울감을 줄였다고 단정할 수 없고, 우울감이 적은 사람이 더 많이 걸었을 가능성도 있다고 설명했다.
연구팀은 무작위 배정 임상시험으로 이 결과를 다시 확인할 계획이다.
연구 결과는 국제학술지에 게재됐다.""",
}
SAMPLE = SAMPLES["진화심리 · 성별 차이"]   # 테스트 호환

st.set_page_config(page_title="근거체크", page_icon="🔎", layout="wide")


@st.cache_resource
def get_rules():
    return load_rules()


@st.cache_resource
def get_llm():
    from geungeo.llm import LLMChecker
    return LLMChecker("gemini", rules=load_rules())


@st.cache_resource(show_spinner="NLI 모델을 불러오는 중... (처음 한 번만)")
def get_nli():
    from geungeo.nli import NLIChecker
    return NLIChecker()


def highlight(text, report):
    """원문을 문장 단위로 칠한 HTML. 모든 원문은 html.escape 후 삽입."""
    out, pos, n = [], 0, 0
    for s in report.sentences:
        out.append(html.escape(text[pos:s.start]).replace("\n", "<br>"))
        body = text[s.start:s.end]
        if s.findings:
            n += 1
            f0 = s.findings[0]
            # 단서 표현은 굵게
            cues = sorted({c for f in s.findings for c in f.cues})
            merged, last = [], 0
            for a, b in cues:
                a = max(a, last)
                if a >= b:
                    continue
                merged.append(html.escape(body[last:a]))
                merged.append(f"<b>{html.escape(body[a:b])}</b>")
                last = b
            merged.append(html.escape(body[last:]))
            labels = " · ".join(f.name for f in s.findings)
            quote = " · 취재원 발언" if s.quoted else ""
            out.append(
                f'<span style="background:{f0.color};padding:2px 4px;border-radius:4px">{"".join(merged)}</span>'
                f'<sup style="font-weight:600;color:#1E2433"> [{n}] {html.escape(labels)}{quote}</sup>'
            )
        elif s.skipped:
            out.append(f'<span style="border-bottom:2px dotted #8A8F99" title="비판 맥락으로 보고 건너뜀">{html.escape(body)}</span>')
        else:
            out.append(html.escape(body))
        pos = s.end
    out.append(html.escape(text[pos:]).replace("\n", "<br>"))
    return "".join(out)


st.title("🔎 근거체크")
st.caption("뉴스 기사에서 근거가 약한 과학적 추론을 찾아 짚어줍니다. 진위를 판정하지 않고, 검토할 지점만 알려줘요.")

left, mid, right = st.columns([1, 2, 1.2], gap="large")

with left:
    st.subheader("기사 입력")
    url = st.text_input("기사 URL", placeholder="https://...")
    text_in = st.text_area("또는 본문 붙여넣기", height=260, key="text_in")
    use_llm = st.toggle("🎯 정확도 높이기 (LLM 사용)",
                        help="LLM이 기사 전체 맥락(제목, 인용문, 다른 문장 내용)을 읽고 판단해요. "
                             "규칙 기반보다 훨씬 정확하지만 기사 하나에 수십 초 걸리고, GEMINI_API_KEY가 필요해요. "
                             "같은 기사는 저장해 두어 두 번째부터는 바로 나와요.")
    use_nli = st.checkbox("🧪 문장 사이 비약 검사 (NLI, 실험 기능)", disabled=use_llm,
                          help="자연어 추론(NLI) 모델로 '연구 결과 → 결론' 사이의 비약을 검사해요. "
                               "pip install -r requirements-nli.txt 가 필요해요.")
    run = st.button("분석하기", type="primary", use_container_width=True)
    st.divider()
    pick = st.selectbox("예시 기사 (직접 작성한 가상 기사)", list(SAMPLES))
    if st.button("예시 기사 불러오기", use_container_width=True):
        st.session_state["article"] = (f"예시: {pick}", SAMPLES[pick])
    if run:
        if url.strip():
            try:
                with st.spinner("기사를 불러오는 중..."):
                    st.session_state["article"] = fetch_article(url.strip())
            except ExtractError as e:
                st.error(str(e))
        elif text_in.strip():
            st.session_state["article"] = ("", text_in)
        else:
            st.warning("URL이나 본문을 넣어 주세요.")

article = st.session_state.get("article")
if not article:
    with mid:
        st.info("왼쪽에 기사 주소나 본문을 넣거나 **예시 기사**를 눌러 보세요.")
    st.stop()

title, text = article
report = None
if use_llm:
    from geungeo.llm import LLMError
    try:
        with st.spinner("🎯 LLM이 기사 전체를 읽고 있어요... (처음엔 수십 초 걸려요)"):
            report = analyze_llm(text, get_llm(), title=title, rules=get_rules())
    except LLMError as e:
        with left:
            st.warning(f"LLM을 쓸 수 없어 빠른 분석(규칙 기반)으로 대신했어요.\n\n{e}")
nli = None
if report is None and use_nli:
    try:
        nli = get_nli()
    except Exception as e:  # transformers 미설치, 모델 다운로드 실패 등
        with left:
            st.warning(f"NLI 모델을 쓸 수 없어요: {e}")
if report is None:
    report = analyze(text, title=title, rules=get_rules(), nli=nli)

with mid:
    st.subheader(title or "본문")
    st.markdown(
        f'<div style="font-size:1.05rem;line-height:1.9">{highlight(text, report)}</div>',
        unsafe_allow_html=True,
    )
    skipped = sum(1 for s in report.sentences if s.skipped)
    if skipped:
        st.caption(f"점선 밑줄 {skipped}문장: 비판하는 맥락(‘~라는 속설은 근거가 없다’ 등)이라 건너뛰었어요.")

LIMIT_STATUS = {
    "article_disclosed": ("📰", "기사에 이미 명시된 연구의 한계예요. 결과의 적용 범위를 판단하는 데 중요해서 다시 강조해요."),
    "check_added": ("🔍", "기사에는 없지만, 기사에 나온 연구 설계에 비추어 알아두면 좋은 주의사항이에요."),
}

with right:
    st.subheader("검토 결과")
    st.info("📄 **분석 수준: Level 1 · 기사 자체 분석**  \n원문 논문은 확인하지 않았어요. "
            "'기사 내 미기재'는 기사에 없다는 뜻이지, 연구에 없다는 뜻이 아니에요.")
    if report.engine.startswith("llm:"):
        st.caption(f"🎯 정확도 높이기 · {report.engine[4:]} 판정 (평가 결과는 README 참고)")
    else:
        st.caption("⚡ 빠른 분석 · 규칙 기반 (문장 탐지는 참고용이에요. 정확한 분석은 '정확도 높이기'를 켜 보세요)")

    counts = report.counts()
    n_flag = len(report.flagged)
    tab1, tab2, tab3, tab4 = st.tabs([f"📝 표현 분석 ({n_flag})",
                                      f"📊 근거 정보 ({len(report.missing)}개 미기재)",
                                      f"⚠️ 해석할 때 주의 ({len(report.limitations)})",
                                      "🔎 원문 연구 후보 (실험)"])
    with tab1:
        st.caption("기사 문장이 연구 근거보다 강하게 말하는 곳이에요.")
        if not counts:
            st.success("검토가 필요한 문장을 찾지 못했어요.")
        else:
            st.write(" · ".join(f"**{k}** {v}" for k, v in counts.most_common()))
            for i, s in enumerate(report.flagged, 1):
                with st.expander(f"[{i}] {s.text[:40]}{'…' if len(s.text) > 40 else ''}", expanded=(i == 1)):
                    if s.quoted:
                        st.caption("취재원 발언: 기자가 아니라 인터뷰 대상의 주장이에요.")
                    for f in s.findings:
                        st.markdown(f"**{f.name}**")
                        st.write(f.why)
                        st.markdown(f"🙋 **확인 질문**: {f.question}")
                        st.caption(f"근거: {f.source}")
    with tab2:
        st.caption("연구를 평가하는 데 필요한 정보가 기사에 나와 있는지예요. 문장 표시와는 따로 판단해요.")
        if not report.checks:
            st.write("연구를 인용하지 않는 기사로 보여서, 해당하는 항목이 없어요.")
        else:
            st.markdown("  \n".join(
                f"{'✅' if c.present else '⚠️'} {c.name}: {'기사에 있음' if c.present else '**기사 내 미기재**'}"
                for c in report.checks))
            for c in report.missing:
                with st.expander(f"⚠️ {c.name}: 기사 내 미기재"):
                    st.write(c.why)
                    st.markdown(f"🙋 **확인 질문**: {c.question}")
    with tab3:
        st.caption("기사를 비판하려는 게 아니라, 독자가 놓치기 쉬운 연구의 한계와 적용 범위를 다시 알려드려요.")
        if not report.engine.startswith("llm:"):
            st.write("이 안내는 왼쪽의 **🎯 정확도 높이기 (LLM 사용)** 를 켜면 볼 수 있어요.")
        elif not report.limitations:
            st.write("짚을 만한 주의사항을 찾지 못했어요.")
        else:
            for lim in report.limitations:
                icon, desc = LIMIT_STATUS.get(lim["status"], LIMIT_STATUS["check_added"])
                with st.container(border=True):
                    st.markdown(f"{icon} **{lim['title']}**")
                    if lim.get("detail"):
                        st.write(lim["detail"])
                    st.caption(desc)
                    for no in lim.get("sentences", []):
                        if 1 <= no <= len(report.sentences):
                            st.caption(f"관련 문장 ({no}): {report.sentences[no - 1].text[:80]}")
    with tab4:
        st.caption("기사가 인용한 연구를 학술 DB(Europe PMC, Crossref)에서 찾아 후보로 보여드려요. "
                   "비슷하다고 같은 연구로 확정하지 않아요. 일치한 단서를 보고 직접 확인해 주세요.")
        key = "papers_" + str(hash(text))
        if st.button("원문 연구 후보 찾기", key="find_papers"):
            from geungeo.papers import find_candidates
            llm = None
            if use_llm:
                try:
                    llm = get_llm()
                except Exception:
                    llm = None
            with st.spinner("학술 DB에서 찾는 중이에요..."):
                st.session_state[key] = find_candidates(text, llm=llm)
        if key in st.session_state:
            clues, cands, notes = st.session_state[key]
            for n in notes:
                st.warning(n)
            if clues:
                with st.expander("기사에서 뽑은 단서"):
                    for c in clues:
                        st.write({k: v for k, v in c.__dict__.items() if v})
                    if not use_llm:
                        st.caption("한국어로만 적힌 학술지·연구진은 '정확도 높이기'를 켜면 영문 단서로 바꿔서 더 잘 찾아요.")
            for c in cands:
                with st.container(border=True):
                    st.markdown(f"**[{c.title or '(제목 없음)'}]({c.url})**" if c.url else f"**{c.title}**")
                    st.caption(f"{c.journal} · {c.year or '연도 미상'} · {c.authors[:80]} · 출처: {c.source}")
                    st.markdown("  ".join(f"{'✅' if v else '❌'} {k}" for k, v in c.matches.items() if v is not None)
                                + f"  → **{c.summary}**")
            if cands:
                st.info("📄 분석 수준은 여전히 **Level 1 (기사 자체 분석)** 이에요. "
                        "후보의 초록과 기사를 대조하는 단계(Level 2)는 아직 사람이 직접 해야 해요.")
    st.divider()
    if report.engine.startswith("llm:"):
        st.caption("LLM 판단도 틀릴 수 있어요. 표시는 '다시 확인해 볼 곳'이지 기사가 틀렸다는 뜻이 아니에요. "
                   "판단 기준은 geungeo/llm.py와 eval/GUIDE.md에 공개되어 있어요.")
    else:
        st.caption("패턴이 있다고 주장이 틀린 것은 아니에요. 규칙은 patterns.yaml에 공개되어 있고, 누구나 고칠 수 있어요.")
