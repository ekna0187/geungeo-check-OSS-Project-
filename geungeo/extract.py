"""뉴스 기사 URL → (제목, 본문). trafilatura로 광고·메뉴를 걷어내고 본문만 추출."""

import json

import trafilatura


class ExtractError(Exception):
    pass


def fetch_article(url):
    html = trafilatura.fetch_url(url)
    if not html:
        raise ExtractError("기사를 불러오지 못했어요. 주소를 확인하거나 본문을 직접 붙여 넣어 주세요.")
    raw = trafilatura.extract(html, output_format="json", with_metadata=True,
                              include_comments=False, include_tables=False)
    if not raw:
        raise ExtractError("이 페이지에서 본문을 찾지 못했어요. 본문을 직접 붙여 넣어 주세요.")
    data = json.loads(raw)
    text = data.get("text") or data.get("raw_text") or ""
    if not text.strip():
        raise ExtractError("본문이 비어 있어요. 본문을 직접 붙여 넣어 주세요.")
    return data.get("title") or "", text
