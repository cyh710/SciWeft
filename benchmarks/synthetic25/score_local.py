"""项目合成题的本地评分器。

    OVERALL = 0.75 * value_score + 0.20 * citation_F1 + 0.05 * refusal_score

- value_score   : 数值按 1e-4 相对容差比较，区间题必须两个端点都对
- citation_F1   : 集合级 F1（多引用题按 gold 多篇算）
- refusal_score : 拒答判定是否与 gold 一致（gold 的 ref_id=is_blank 视为应拒答）

用法：python benchmarks/synthetic25/score_local.py <solution.csv> <predictions.csv>
"""
from __future__ import annotations

import re
import sys

import pandas as pd

W_VALUE, W_CITE, W_REFUSE = 0.75, 0.20, 0.05
BLANK = "is_blank"


def _norm(v) -> str:
    s = str(v).strip()
    if s.lower() in ("", "nan", "none"):
        return BLANK
    return s


def _num(s: str) -> float | None:
    s = s.replace(",", "").replace("$", "").strip()
    try:
        return float(s)
    except ValueError:
        return None


def value_match(pred: str, gold: str) -> bool:
    pred, gold = _norm(pred), _norm(gold)
    if pred == gold:
        return True
    pr, gr = re.fullmatch(r"\(\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\)", pred), \
        re.fullmatch(r"\(\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\)", gold)
    if pr and gr:
        return all(abs(float(a) - float(b)) <= 1e-4 * max(1.0, abs(float(b)))
                   for a, b in zip(pr.groups(), gr.groups()))
    a, b = _num(pred), _num(gold)
    if a is not None and b is not None:
        return abs(a - b) <= 1e-4 * max(1.0, abs(b))
    return pred.lower() == gold.lower()


def parse_refs(raw) -> set[str]:
    s = _norm(raw)
    if s == BLANK:
        return set()
    return {t.strip().strip("'\"[] ") for t in re.split(r"[;,]", s) if t.strip("'\"[] ")}


def score(sol: pd.DataFrame, pred: pd.DataFrame) -> dict:
    gold = sol.set_index("id")
    pred = pred.set_index("id")
    rows = []
    for qid, g in gold.iterrows():
        p = pred.loc[qid] if qid in pred.index else None
        gold_blank = parse_refs(g["ref_id"]) == set()
        pred_blank = _norm(p["answer_value"]) == BLANK if p is not None else True
        v = value_match(p["answer_value"], g["answer_value"]) if p is not None else False
        gp, pp = parse_refs(g["ref_id"]), (parse_refs(p["ref_id"]) if p is not None else set())
        if gp or pp:
            tp = len(gp & pp)
            prec = tp / len(pp) if pp else 0.0
            rec = tp / len(gp) if gp else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        else:
            f1 = 1.0
        rows.append({"id": qid, "value": float(v), "cite_f1": f1,
                     "refusal": float(gold_blank == pred_blank)})
    df = pd.DataFrame(rows)
    out = {
        "n": len(df),
        "value_score": round(df["value"].mean(), 4),
        "citation_f1": round(df["cite_f1"].mean(), 4),
        "refusal_score": round(df["refusal"].mean(), 4),
    }
    out["OVERALL"] = round(W_VALUE * out["value_score"] + W_CITE * out["citation_f1"]
                           + W_REFUSE * out["refusal_score"], 4)
    return out


def main() -> None:
    if len(sys.argv) < 3:
        print("usage: python Score.py <solution.csv> <predictions.csv>")
        sys.exit(2)
    sol = pd.read_csv(sys.argv[1], encoding="utf-8-sig")
    pred = pd.read_csv(sys.argv[2], encoding="utf-8-sig")
    print("=== local stand-in score (NOT the official Score.py) ===")
    for k, v in score(sol, pred).items():
        print(f"{k:>14}: {v}")
    print("=" * 55)


if __name__ == "__main__":
    main()
