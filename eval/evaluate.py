"""라벨링한 실제 기사로 근거체크의 신뢰도를 측정

    # 기본: 패턴별 정밀도·재현율 + 빠진 정보 체크 정확도
    python eval/evaluate.py eval/labels_A

    # 두 사람이 같은 기사를 라벨링했다면: 사람 간 일치도(Cohen's kappa)도 계산
    python eval/evaluate.py eval/labels_A --second eval/labels_B

    # NLI 실험 기능까지 함께 평가 (transformers 필요)
    python eval/evaluate.py eval/labels_A --nli

    # 규칙 대신 LLM 판정을 평가 (gemini: GEMINI_API_KEY 필요 / ollama: 로컬 모델)
    python eval/evaluate.py eval/labels_A --llm gemini
    python eval/evaluate.py eval/labels_A --llm ollama --llm-model qwen2.5:7b

    # 예전(옛 라벨 체계) 프롬프트로 비교
    python eval/evaluate.py eval/labels_A --llm gemini --prompt v2
    python eval/evaluate.py eval/labels_A --llm gemini --prompt v0   # 기준 없이 "그냥 묻기" (문장 표시 여부만 채점)

채점은 라벨 체계 v3(geungeo/labels.py)로 한다. 옛 라벨(animal, overgeneral, justso)이 적힌 정답이나
옛 방식의 예측은 자동으로 새 라벨로 바꿔 읽는다 (animal→scope, overgeneral→scope, justso→naturalistic).

결과는 화면에 표로 출력하고, <prefix>_results.json 과 <prefix>_errors.csv(틀린 문장 목록)로 저장한다.
"""

import argparse
import csv
import json
import os
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from geungeo import labels as L  # noqa: E402
from geungeo.analyzer import analyze_sentence, check_article  # noqa: E402
from geungeo.rules import load_rules  # noqa: E402

YES, NO, NA = "있음", "없음", "해당없음"


# ── 읽기 ────────────────────────────────────────────────────────────
def parse_labels(cell):
    return {x for x in re.split(r"[,;/\s]+", (cell or "").strip()) if x}


def load_sentences(prefix):
    rows = list(csv.DictReader(open(prefix + "_sentences.csv", encoding="utf-8-sig")))
    for r in rows:
        r["gold_raw"] = parse_labels(r.get("label"))
        r["gold"] = L.normalize(r["gold_raw"])   # 옛 라벨 → 새 체계 상위 라벨
    return rows


def load_articles(prefix):
    path = prefix + "_articles.csv"
    if not os.path.exists(path):
        return {}
    out = {}
    for r in csv.DictReader(open(path, encoding="utf-8-sig")):
        # 빈칸은 '아직 안 채움'으로 보고 채점하지 않는다 (예: v3로 변환하며 새로 생긴 ci·limitations 칸)
        vals = {k: v.strip() for k, v in r.items() if k and k not in ("article", "note") and v and v.strip()}
        for k, v in list(vals.items()):
            if v not in (YES, NO, NA):
                print(f"⚠ {r['article']} {k}: '{v[:20]}…' 는 있음/없음/해당없음이 아니라서 채점에서 뺐어요")
                del vals[k]
        out[r["article"]] = vals
    return out


def _has_article_labels(prefix):
    path = prefix + "_articles.csv"
    if not os.path.exists(path):
        return False
    return any(v.strip() for r in csv.DictReader(open(path, encoding="utf-8-sig"))
               for k, v in r.items() if k not in ("article", "note") and v)


# ── 지표 ────────────────────────────────────────────────────────────
def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = 2 * p * r / (p + r) if p and r else None
    return p, r, f


def cohen_kappa(a, b):
    """같은 길이의 라벨 목록 두 개 → Cohen's kappa (두 사람이 우연 이상으로 얼마나 일치하는가)"""
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(a) | set(b)) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def fmt(x):
    return "  -  " if x is None else f"{x * 100:5.1f}%"


# ── 평가 ────────────────────────────────────────────────────────────
def predict(rows, rules, nli=None):
    """문장마다 예측 패턴 집합. nli가 있으면 기사별로 문장 사이 비약(leap)도 예측."""
    for r in rows:
        r["pred"] = L.normalize(analyze_sentence(r["sentence"], rules))
    if nli is not None:
        by_article = defaultdict(list)
        for r in rows:
            by_article[r["article"]].append(r)
        for sents in by_article.values():
            for leap in nli.check([r["sentence"] for r in sents]):
                sents[leap.claim_index]["pred"].add("leap")
    return rows


def eval_sentences(rows, pattern_ids):
    res = {}
    for pid in pattern_ids:
        tp = sum(pid in r["gold"] and pid in r["pred"] for r in rows)
        fp = sum(pid not in r["gold"] and pid in r["pred"] for r in rows)
        fn = sum(pid in r["gold"] and pid not in r["pred"] for r in rows)
        p, rcl, f = prf(tp, fp, fn)
        res[pid] = {"TP": tp, "FP": fp, "FN": fn, "precision": p, "recall": rcl, "f1": f}
    # 문장 단위 "검토 필요 여부" (패턴 종류는 무시하고 표시했나/안 했나)
    tp = sum(bool(r["gold"]) and bool(r["pred"]) for r in rows)
    fp = sum(not r["gold"] and bool(r["pred"]) for r in rows)
    fn = sum(bool(r["gold"]) and not r["pred"] for r in rows)
    p, rcl, f = prf(tp, fp, fn)
    res["(문장 표시 여부)"] = {"TP": tp, "FP": fp, "FN": fn, "precision": p, "recall": rcl, "f1": f}
    return res


def predict_llm(rows, llm):
    """LLM이 기사마다 문장 라벨 + 빠진 정보 체크를 예측. 반환: {기사 id: {체크 id: 값}}"""
    by_article = defaultdict(list)
    for r in rows:
        r["pred"] = set()
        by_article[r["article"]].append(r)
    checks = {}
    for i, (aid, sents) in enumerate(by_article.items(), 1):
        print(f"  [{i}/{len(by_article)}] {aid} 요청 중...", flush=True)
        res = llm.analyze([r["sentence"] for r in sents])
        for no, labels in res.labels.items():
            sents[no - 1]["pred"] |= labels if llm.prompt == "v0" else L.normalize(labels)
            sents[no - 1]["reason"] = res.reasons.get(no, "")
        checks[aid] = res.checks
        print(f"           → {'캐시에서 불러옴' if res.cached else '완료'} (표시 {len(res.labels)}문장)", flush=True)
    return checks


def eval_checks(rows, gold_articles, rules, pred_checks=None):
    texts = defaultdict(list)
    for r in rows:
        texts[r["article"]].append(r["sentence"])
    res = {}
    for c in rules.checks:
        pairs = []
        for aid, sents in texts.items():
            if aid not in gold_articles or c.id not in gold_articles[aid]:
                continue   # 정답 파일에 이 체크 칸이 없으면(예전 양식) 채점하지 않음
            if pred_checks is not None:
                if c.id not in pred_checks.get(aid, {}):
                    continue   # 이 방식이 예측하지 않는 체크 (예: LLM v2 의 ci·limitations)
                pred = pred_checks.get(aid, {}).get(c.id, NA)
            else:
                state = c.evaluate(" ".join(sents))
                pred = NA if state is None else (YES if state else NO)
            pairs.append((gold_articles[aid].get(c.id, NA), pred))
        if not pairs:
            continue
        acc = sum(g == p for g, p in pairs) / len(pairs)
        # "없음" 경고를 양성으로 본 정밀도·재현율
        tp = sum(g == NO and p == NO for g, p in pairs)
        fp = sum(g != NO and p == NO for g, p in pairs)
        fn = sum(g == NO and p != NO for g, p in pairs)
        p, rcl, _ = prf(tp, fp, fn)
        res[c.id] = {"name": c.name, "n": len(pairs), "accuracy": acc,
                     "missing_precision": p, "missing_recall": rcl}
    return res


def agreement(rows_a, rows_b, arts_a, arts_b, pattern_ids, rules):
    key = lambda r: (r["article"], r["no"])  # noqa: E731
    b = {key(r): r for r in rows_b}
    common = [r for r in rows_a if key(r) in b]
    out = {"sentences_compared": len(common), "patterns": {}, "checks": {}}
    for pid in pattern_ids:
        out["patterns"][pid] = cohen_kappa([pid in r["gold"] for r in common],
                                           [pid in b[key(r)]["gold"] for r in common])
    out["patterns"]["(문장 표시 여부)"] = cohen_kappa([bool(r["gold"]) for r in common],
                                                [bool(b[key(r)]["gold"]) for r in common])
    ids = [a for a in arts_a if a in arts_b]
    for c in rules.checks:
        out["checks"][c.id] = cohen_kappa([arts_a[a].get(c.id, NA) for a in ids],
                                          [arts_b[a].get(c.id, NA) for a in ids]) if ids else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefix", help="make_sheet.py 의 --out 과 같은 값 (예: eval/labels_A)")
    ap.add_argument("--second", help="두 번째 라벨러의 prefix (일치도 계산)")
    ap.add_argument("--nli", action="store_true", help="NLI 실험 기능도 평가")
    ap.add_argument("--llm", choices=["gemini", "ollama"], help="규칙 대신 LLM 판정을 평가")
    ap.add_argument("--llm-model", help="LLM 모델 이름 (기본: gemini-4-hydrogen / qwen2.5:7b)")
    ap.add_argument("--prompt", choices=["v0", "v2", "v3"], default="v3",
                    help="LLM 프롬프트 버전 (기본 v3 · v2 옛 체계 · v0 기준 없이 그냥 묻기)")
    args = ap.parse_args()

    rules = load_rules()
    rows = load_sentences(args.prefix)
    arts = load_articles(args.prefix)
    if not any(r["gold"] for r in rows) and not _has_article_labels(args.prefix):
        sys.exit("아직 라벨링 전이에요: 정답이 하나도 없어서 채점하지 않았어요.\n"
                 f"{args.prefix}_sentences.csv 와 _articles.csv 를 먼저 채워 주세요. (결과 파일도 만들지 않았어요)")
    pred_checks = None
    out_prefix = args.prefix
    if args.llm:
        from geungeo.llm import LLMChecker, LLMError
        llm = LLMChecker(args.llm, args.llm_model, rules=rules, prompt=args.prompt)
        print(f"LLM 판정: {llm.model_name} · 프롬프트 {llm.prompt}")
        try:
            pred_checks = predict_llm(rows, llm)
        except LLMError as e:
            sys.exit(f"\n중단: {e}\n(이미 받은 결과는 .cache/llm/ 에 저장돼 있어 다시 실행하면 이어서 진행돼요.)")
        out_prefix = args.prefix + "_llm_" + re.sub(r"[^A-Za-z0-9.]+", "-", llm.model_name) + "_" + llm.prompt
        print()
    else:
        nli = None
        if args.nli:
            from geungeo.nli import NLIChecker
            nli = NLIChecker()
        predict(rows, rules, nli)

    v0 = bool(args.llm) and args.prompt == "v0"
    for r in rows:
        r["pred"] = r["pred"] if v0 else L.normalize(r["pred"])   # 옛 방식 예측도 새 체계로
    pattern_ids = list(L.LABELS)
    # 방식마다 원래 예측할 수 없는 라벨 (정답에서 빼지 않고, 표에 '지원 안 함'으로 표시)
    if v0:
        unsupported = set(L.LABELS)   # 라벨 종류를 묻지 않음 → 문장 표시 여부만 의미 있음
    elif args.llm:
        unsupported = {"certainty"} if args.prompt == "v2" else set()
    else:
        unsupported = {"certainty"} | (set() if args.nli else {"leap"})
    bad = {t for r in rows for t in L.unknown(r["gold_raw"])}
    if bad:
        print(f"⚠ 알 수 없는 라벨: {sorted(bad)} (오타인지 확인하세요. 채점에서 빠졌어요)")

    n_art = len({r["article"] for r in rows})
    print(f"기사 {n_art}건 · 문장 {len(rows)}개 · 정답 표시된 문장 {sum(bool(r['gold']) for r in rows)}개\n")
    sres = eval_sentences(rows, pattern_ids)
    print(f"{'패턴':<20}{'정밀도':>8}{'재현율':>8}{'F1':>8}{'TP':>5}{'FP':>5}{'FN':>5}")
    for pid, m in sres.items():
        tail = "  (이 방식은 지원 안 함)" if pid in unsupported else ""
        print(f"{pid:<20}{fmt(m['precision']):>8}{fmt(m['recall']):>8}{fmt(m['f1']):>8}{m['TP']:>5}{m['FP']:>5}{m['FN']:>5}{tail}")

    cres = eval_checks(rows, arts, rules, pred_checks) if arts else {}
    if cres:
        print(f"\n{'빠진 정보 체크':<16}{'정확도':>8}{'없음-정밀도':>12}{'없음-재현율':>12}{'기사':>5}")
        for cid, m in cres.items():
            print(f"{m['name']:<16}{fmt(m['accuracy']):>8}{fmt(m['missing_precision']):>12}"
                  f"{fmt(m['missing_recall']):>12}{m['n']:>5}")

    ares = None
    if args.second:
        ares = agreement(rows, load_sentences(args.second), arts, load_articles(args.second), pattern_ids, rules)
        print(f"\n라벨러 간 일치도 (Cohen's kappa, 문장 {ares['sentences_compared']}개)")
        for k, v in list(ares["patterns"].items()) + list(ares["checks"].items()):
            print(f"  {k:<20} {'-' if v is None else f'{v:.2f}'}")
        print("  해석 기준(대략): 0.8 이상 매우 높음 · 0.6~0.8 높음 · 0.4~0.6 보통 · 0.4 미만 낮음")

    with open(out_prefix + "_results.json", "w", encoding="utf-8") as f:
        json.dump({"scheme": L.SCHEME, "unsupported": sorted(unsupported),
                   "sentences": sres, "checks": cres, "agreement": ares}, f, ensure_ascii=False, indent=2)
    with open(out_prefix + "_errors.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["article", "no", "sentence", "gold", "pattern", "type", "llm_reason"])
        for r in rows:
            if v0:   # 라벨 종류가 없으니 문장 단위로만 기록
                if r["pred"] and not r["gold"]:
                    w.writerow([r["article"], r["no"], r["sentence"], "", "(표시)", "오탐(FP)", r.get("reason", "")])
                elif r["gold"] and not r["pred"]:
                    w.writerow([r["article"], r["no"], r["sentence"], ",".join(sorted(r["gold"])), "(표시)", "놓침(FN)", ""])
                continue
            for pid in sorted(r["pred"] - r["gold"]):
                w.writerow([r["article"], r["no"], r["sentence"], ",".join(sorted(r["gold"])), pid, "오탐(FP)", r.get("reason", "")])
            for pid in sorted(r["gold"] - r["pred"]):
                w.writerow([r["article"], r["no"], r["sentence"], ",".join(sorted(r["gold"])), pid, "놓침(FN)", r.get("reason", "")])
    print(f"\n저장: {out_prefix}_results.json, {out_prefix}_errors.csv")


if __name__ == "__main__":
    main()
