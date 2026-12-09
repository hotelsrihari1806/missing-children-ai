"""Synthetic demo data so the dashboard can be shown before real cases exist.
Every row is flagged is_demo=True, has no photo and is excluded from the default analytics view."""
import random
from datetime import datetime, timedelta
from constants import STATES
from extensions import db
from models import Case, MatchCandidate, SearchLog, User

W_STATES = ["Telangana", "Maharashtra", "Uttar Pradesh", "Delhi", "Karnataka", "West Bengal", "Bihar", "Tamil Nadu",
            "Andhra Pradesh", "Rajasthan"]
METHODS = ["face_search", "public_tip", "police", "family", "text_search", "other"]
M_W = [30, 22, 22, 14, 7, 5]


def _owner():
    u = User.query.filter_by(username="demo_reporter").first()
    if not u:
        u = User(username="demo_reporter", email="demo@example.invalid", role="user")
        u.set_password(random.choice("abcdef") * 4 + "Zz9!demo")
        db.session.add(u)
        db.session.flush()
    return u


def seed_demo(n=160, seed=7):
    rnd = random.Random(seed)
    owner, now, made = _owner(), datetime.utcnow(), []
    for i in range(n):
        age = min(18, max(1, int(rnd.gauss(12, 4))))
        created = now - timedelta(days=rnd.uniform(1, 340))
        # younger children are resolved more often and faster (synthetic assumption, stated in the README)
        p_found = 0.82 - 0.018 * max(0, age - 4)
        p_found = max(0.35, min(0.88, p_found))
        found = rnd.random() < p_found
        hours = rnd.lognormvariate(4.1, 1.0) * (0.8 if age < 10 else 1.15) if found else None
        c = Case(name=f"Demo case {i + 1:03d}", age=age, gender=rnd.choices(["Male", "Female", "Other"], [52, 46, 2])[0],
                 last_seen_date=created - timedelta(hours=rnd.uniform(1, 72)),
                 state=rnd.choice(W_STATES) if rnd.random() < 0.85 else rnd.choice(STATES),
                 location="Demo location", description="Synthetic demo record", features="",
                 contact_name="Demo", contact_phone="0000000000", reported_by=owner.id, created_at=created,
                 status="found" if found else "missing", is_demo=True)
        if found:
            c.found_at = created + timedelta(hours=hours)
            if c.found_at > now:
                c.found_at = now - timedelta(hours=rnd.uniform(1, 20))
            c.resolution_method = rnd.choices(METHODS, M_W)[0]
        db.session.add(c)
        made.append(c)
    db.session.flush()
    for _ in range(70):                                  # synthetic reviewed searches
        log = SearchLog(user_id=owner.id, kind="photo", is_demo=True,
                        created_at=now - timedelta(days=rnd.uniform(0, 300)))
        k = rnd.randint(1, 4)
        top_ok = rnd.random() < 0.72
        sims = sorted([rnd.gauss(0.52, 0.07) if (i == 0 and top_ok) else rnd.gauss(0.33, 0.04) for i in range(k)], reverse=True)
        log.n_results, log.top_score = k, sims[0]
        for r, (s, c) in enumerate(zip(sims, rnd.sample(made, k)), 1):
            fb = None if rnd.random() < 0.2 else ("confirmed" if (r == 1 and top_ok) else "rejected")
            log.candidates.append(MatchCandidate(case_id=c.id, rank=r, similarity=round(max(0.2, s), 3), feedback=fb))
        db.session.add(log)
    db.session.commit()
    return n


def clear_demo():
    ids = [c.id for c in Case.query.filter_by(is_demo=True).all()]
    if ids:   # children first (foreign keys), then parents
        MatchCandidate.query.filter(MatchCandidate.case_id.in_(ids)).delete(synchronize_session=False)
    SearchLog.query.filter_by(is_demo=True).delete()
    n = Case.query.filter_by(is_demo=True).delete()
    db.session.commit()
    return n
