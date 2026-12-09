"""All dashboard numbers are computed here with pandas, so each metric is easy to explain and test."""
import math
from datetime import datetime
import numpy as np
import pandas as pd
from models import Case, MatchCandidate, SearchLog, AGE_BINS

GROUP_ORDER = [b[2] for b in AGE_BINS]
TIME_BUCKETS = [("Under 1 day", 0, 24), ("1–3 days", 24, 72), ("3–7 days", 72, 168),
                ("1–4 weeks", 168, 672), ("Over 4 weeks", 672, 10 ** 9)]
METHOD_LABELS = {"face_search": "Photo search", "text_search": "Description search", "public_tip": "Tip from the public",
                 "police": "Police", "family": "Family or friends", "other": "Other"}


def wilson(k, n, z=1.96):
    """95% Wilson score interval for a proportion, in percent. Honest about small samples."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return round(max(0, (c - m) / d) * 100, 1), round(min(1, (c + m) / d) * 100, 1)


def _rate(k, n):
    lo, hi = wilson(k, n)
    return {"n": int(n), "found": int(k), "rate": round(k / n * 100, 1) if n else 0.0, "lo": lo, "hi": hi}


def _frame(include_demo):
    q = Case.query if include_demo else Case.query.filter_by(is_demo=False)
    rows = [{"id": c.id, "age": c.age, "group": c.age_group, "gender": c.gender, "state": c.state, "status": c.status,
             "created": c.created_at, "found": c.found_at, "method": c.resolution_method,
             "hours": c.hours_to_resolve} for c in q.all()]
    return pd.DataFrame(rows)


def matcher_stats(include_demo):
    q = (MatchCandidate.query.join(SearchLog, MatchCandidate.search_id == SearchLog.id)
         .filter(SearchLog.kind == "photo"))
    if not include_demo:
        q = q.filter(SearchLog.is_demo.is_(False))
    cands = pd.DataFrame([{"s": m.search_id, "rank": m.rank, "sim": m.similarity, "fb": m.feedback} for m in q.all()])
    sq = SearchLog.query.filter_by(kind="photo")
    if not include_demo:
        sq = sq.filter_by(is_demo=False)
    n_searches = sq.count()
    out = {"searches": n_searches, "with_candidates": 0, "reviewed_searches": 0, "p1": None, "hit5": None,
           "confirmed": 0, "rejected": 0, "avg_sim_confirmed": None, "avg_sim_rejected": None}
    if cands.empty:
        return out
    out["with_candidates"] = int(cands["s"].nunique())
    rev = cands[cands["fb"].notna()]
    out["confirmed"] = int((rev["fb"] == "confirmed").sum())
    out["rejected"] = int((rev["fb"] == "rejected").sum())
    out["reviewed_searches"] = int(rev["s"].nunique())
    r1 = rev[rev["rank"] == 1]
    if len(r1):
        k = int((r1["fb"] == "confirmed").sum())
        out["p1"] = _rate(k, len(r1))
    # Hit@5 is only exact when every suggestion of a search was reviewed, so use those searches only.
    full = cands.groupby("s")["fb"].apply(lambda s: s.notna().all())
    full_ids = full[full].index
    if len(full_ids):
        hits = cands[cands["s"].isin(full_ids)].groupby("s")["fb"].apply(lambda s: (s == "confirmed").any())
        out["hit5"] = _rate(int(hits.sum()), len(hits))
    if out["confirmed"]:
        out["avg_sim_confirmed"] = round(float(rev[rev["fb"] == "confirmed"]["sim"].mean()), 3)
    if out["rejected"]:
        out["avg_sim_rejected"] = round(float(rev[rev["fb"] == "rejected"]["sim"].mean()), 3)
    return out


def build_analytics(include_demo=False):
    df = _frame(include_demo)
    data = {"empty": df.empty, "include_demo": include_demo}
    data["matcher"] = matcher_stats(include_demo)
    if df.empty:
        return data

    total, found = len(df), int((df["status"] == "found").sum())
    solved = df[df["status"] == "found"].dropna(subset=["hours"])
    data["kpi"] = {"total": total, "missing": total - found, "found": found, "overall": _rate(found, total),
                   "median_hours": round(float(solved["hours"].median()), 1) if len(solved) else None,
                   "p90_hours": round(float(solved["hours"].quantile(0.9)), 1) if len(solved) else None,
                   "solved_n": int(len(solved))}

    g = df.groupby("group")["status"].agg(n="count", k=lambda s: int((s == "found").sum())).reindex(GROUP_ORDER).dropna()
    data["by_age"] = [{"label": i, **_rate(int(r.k), int(r.n))} for i, r in g.iterrows()]
    data["by_gender"] = [{"label": k, "n": int(v)} for k, v in df["gender"].value_counts().items()]

    s = df.groupby("state")["status"].agg(n="count", k=lambda x: int((x == "found").sum())).sort_values("n", ascending=False).head(8)
    data["by_state"] = [{"label": i, **_rate(int(r.k), int(r.n))} for i, r in s.iterrows()]

    months = pd.period_range(end=pd.Timestamp(datetime.utcnow()), periods=12, freq="M")
    rep = df["created"].dt.to_period("M").value_counts()
    res = df["found"].dropna().dt.to_period("M").value_counts()
    data["monthly"] = {"labels": [m.strftime("%b %y") for m in months],
                       "reported": [int(rep.get(m, 0)) for m in months],
                       "resolved": [int(res.get(m, 0)) for m in months]}

    data["time_buckets"] = [{"label": lab, "n": int(((solved["hours"] >= lo) & (solved["hours"] < hi)).sum())}
                            for lab, lo, hi in TIME_BUCKETS]
    mc = solved["method"].fillna("other").value_counts()
    data["methods"] = [{"label": METHOD_LABELS.get(k, k), "n": int(v)} for k, v in mc.items()]
    data["insights"] = _insights(data)
    return data


def _insights(d):
    out, k = [], d["kpi"]
    out.append(f"{k['found']} of {k['total']} reported cases are resolved ({k['overall']['rate']}%, 95% range {k['overall']['lo']}–{k['overall']['hi']}%).")
    if k["median_hours"] is not None:
        days = k["median_hours"] / 24
        out.append(f"Half of resolved cases closed within {days:.1f} days; 9 in 10 within {k['p90_hours'] / 24:.1f} days.")
    groups = [g for g in d["by_age"] if g["n"] >= 5]
    if len(groups) >= 2:
        best = max(groups, key=lambda g: g["rate"])
        worst = min(groups, key=lambda g: g["rate"])
        out.append(f"Age {best['label']} has the highest recovery rate ({best['rate']}%, n={best['n']}); age {worst['label']} the lowest ({worst['rate']}%, n={worst['n']}).")
    m = d["matcher"]
    if m["p1"]:
        out.append(f"When reviewers rated the top face-search result, it was correct {m['p1']['rate']}% of the time (n={m['p1']['n']}).")
    return out
