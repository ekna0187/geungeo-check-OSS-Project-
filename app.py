"""근거체크 웹 화면 (Streamlit)

실행:  streamlit run app.py
"""

import html

import streamlit as st

from geungeo.analyzer import analyze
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
    use_nli = st.checkbox("🧪 문장 사이 비약 검사 (실험 기능)",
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
nli = None
if use_nli:
    try:
        nli = get_nli()
    except Exception as e:  # transformers 미설치, 모델 다운로드 실패 등
        with left:
            st.warning(f"NLI 모델을 쓸 수 없어요: {e}")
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

with right:
    st.subheader("검토 결과")
    if report.checks:
        st.markdown("**기사에 있는 정보**")
        st.markdown("  \n".join(
            f"{'✅' if c.present else '⚠️'} {c.name}: {'있음' if c.present else '**없음**'}" for c in report.checks))
        for c in report.missing:
            with st.expander(f"⚠️ {c.name} 없음"):
                st.write(c.why)
                st.markdown(f"🙋 **확인 질문**: {c.question}")
        st.divider()
    counts = report.counts()
    if not counts:
        st.success("검토가 필요한 문장을 찾지 못했어요.")
    else:
        st.markdown("**검토가 필요한 문장**")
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
    st.divider()
    st.caption("패턴이 있다고 주장이 틀린 것은 아니에요. 규칙은 patterns.yaml에 공개되어 있고, 누구나 고칠 수 있어요.")
