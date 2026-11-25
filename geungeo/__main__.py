"""명령줄 사용법:
    python -m geungeo --text "여자는 원래 길을 잘 못 찾는다."
    python -m geungeo --file article.txt
    python -m geungeo --url https://news.example.com/article/123
"""

import argparse
import sys

from .analyzer import analyze


def main():
    ap = argparse.ArgumentParser(prog="geungeo", description="근거체크: 뉴스 속 유사과학 추론 탐지")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--text")
    g.add_argument("--file")
    g.add_argument("--url")
    args = ap.parse_args()

    title = ""
    if args.url:
        from .extract import ExtractError, fetch_article
        try:
            title, text = fetch_article(args.url)
        except ExtractError as e:
            sys.exit(str(e))
    elif args.file:
        with open(args.file, encoding="utf-8") as f:
            text = f.read()
    else:
        text = args.text

    report = analyze(text, title=title)
    if title:
        print(f"제목: {title}\n")
    if report.checks:
        print("기사에 있는 정보: " + " · ".join(
            f"{c.name} {'있음' if c.present else '없음'}" for c in report.checks))
        for c in report.missing:
            print(f"  ⚠ {c.name} 없음 — {c.question}")
        print()
    if not report.flagged:
        print("검토가 필요한 문장을 찾지 못했어요.")
        return
    for i, s in enumerate(report.flagged, 1):
        tag = " (취재원 발언)" if s.quoted else ""
        print(f"[{i}] {s.text}{tag}")
        for f in s.findings:
            print(f"    - {f.name}: {f.why}")
            print(f"      확인 질문: {f.question}")
        print()
    print("요약: " + ", ".join(f"{k} {v}" for k, v in report.counts().most_common()))


if __name__ == "__main__":
    main()
