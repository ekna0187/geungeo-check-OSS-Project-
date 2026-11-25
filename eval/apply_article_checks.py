"""CI·limitations 검토 표를 기사 체크 정답(*_articles.csv)의 ci, limitations 칸에 반영한다.

    python eval/apply_article_checks.py eval/labels_D eval/labels_D_ci_limitations.csv

검토 표(article_id, CI, limitations, limitations_basis)를 아래 기준으로 있음/없음/해당없음으로 바꾼다.

ci (신뢰구간)
  - 이 체크는 "통계적으로 유의" 같은 주장이 있는 기사에만 해당한다 (GUIDE: effect·pvalue와 같은 조건).
    그래서 같은 기사의 effect 칸이 해당없음이면 ci도 해당없음.
  - 그 밖에는 표의 값대로: "기사 내 미기재" → 없음 (기사에 공개되지 않았다는 뜻. 원문 논문에 CI가 없다는 뜻이 아님)
    CI 수치가 기사에 있다고 적혀 있으면 → 있음.
limitations (기사가 연구 한계를 밝혔는가)
  - limitations_basis 에 "기사 명시"가 있으면 → 있음 (기사에서 직접 언급한 한계가 있음)
  - "연구설계상 주의", "기사 내 정보 부족"뿐이면 → 없음 (근거체크가 짚어야 할 주의사항이지, 기사가 밝힌 한계는 아님)
  - 연구를 인용하지 않는 기사(같은 기사의 sample 칸이 해당없음) → 해당없음

표의 설명 문장은 note 칸에 [한계: 기사 명시] / [한계: 설계상 주의] 로 구분해 남긴다.
원본은 _articles_before_checks.csv 로 백업한다.
"""

import argparse
import csv
import os
import shutil

YES, NO, NA = "있음", "없음", "해당없음"
CHECK_COLS = ["sample", "source", "design", "effect", "pvalue", "ci", "replication", "limitations"]


def ci_value(text, effect):
    if effect in ("", NA):
        return NA
    t = text.replace(" ", "")
    if "미기재" in t or "없음" in t or "확인불가" in t:
        return NO
    return YES


def lim_value(basis, sample):
    if sample == NA:
        return NA
    return YES if "기사명시" in basis.replace(" ", "") or "기사에서명시" in basis.replace(" ", "") else NO


def read_table(path):
    """머리글이 4칸(article_id, CI, limitations, limitations_basis)인데 줄은 5칸(CI 설명이 한 칸 더)인
    경우도 있어서, 칸 수를 보고 읽는다."""
    out = {}
    rd = csv.reader(open(path, encoding="utf-8-sig"))
    next(rd)
    for row in rd:
        if not row or not row[0].strip():
            continue
        if len(row) >= 5:
            aid, ci, ci_detail, lim, basis = row[:5]
        else:
            aid, ci, lim, basis = (row + [""] * 4)[:4]
            ci_detail = ""
        out[aid.strip()] = {"CI": ci.strip(), "CI_detail": ci_detail.strip(),
                            "limitations": lim.strip(), "limitations_basis": basis.strip()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix", help="정답 prefix (예: eval/labels_D)")
    ap.add_argument("table", help="CI·limitations 검토 표 CSV")
    args = ap.parse_args()

    path = args.prefix + "_articles.csv"
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    table = read_table(args.table)

    missing = [r["article"] for r in rows if r["article"] not in table]
    extra = [a for a in table if a not in {r["article"] for r in rows}]
    print(f"{'기사':<10} {'effect':<8} {'ci':<8} {'limitations':<12} 근거")
    for r in rows:
        t = table.get(r["article"])
        if not t:
            continue
        r["ci"] = ci_value(t.get("CI", ""), r.get("effect", "").strip())
        r["limitations"] = lim_value(t.get("limitations_basis", ""), r.get("sample", "").strip())
        tag = "기사 명시" if r["limitations"] == YES else ("설계상 주의" if r["limitations"] == NO else "해당없음")
        extra_note = (f"[CI: {t['CI']}{' — ' + t['CI_detail'] if t['CI_detail'] else ''}] "
                      f"[한계: {tag} ({t['limitations_basis']})] {t['limitations']}")
        base = r.get("note", "").split(" | [CI:", 1)[0].strip()   # 다시 돌려도 메모가 두 번 붙지 않게
        r["note"] = (base + " | " + extra_note).strip(" |")
        print(f"{r['article']:<10} {r.get('effect', ''):<8} {r['ci']:<8} {r['limitations']:<12} {t['limitations_basis']}")

    if missing:
        print(f"⚠ 표에 없는 기사 (그대로 둠): {', '.join(missing)}")
    if extra:
        print(f"⚠ 정답 파일에 없는 기사 (무시): {', '.join(extra)}")

    backup = args.prefix + "_articles_before_checks.csv"
    if not os.path.exists(backup):
        shutil.copyfile(path, backup)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["article", *CHECK_COLS, "note"])
        w.writeheader()
        w.writerows({k: r.get(k, "") for k in ["article", *CHECK_COLS, "note"]} for r in rows)
    print(f"→ {path}  (원본 백업: {backup})")


if __name__ == "__main__":
    main()
