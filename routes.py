import io
import re
from datetime import datetime
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from flask import (Blueprint, Response, abort, current_app, flash, jsonify, redirect, render_template,
                   request, url_for)
from flask_login import current_user, login_required, login_user, logout_user

from constants import GENDERS, METHODS, STATES
from extensions import db, limiter
from models import Case, CaseEvent, CasePhoto, MatchCandidate, SearchLog, Tip, User
from services.analytics_service import build_analytics, METHOD_LABELS
from services.face_engine import get_engine
from services.images import ImageError, load_upload, thumb_data_uri
from services.text_search import search_text

bp = Blueprint("main", __name__)


# ---------------------------------------------------------------- helpers
def can_manage(case):
    return current_user.is_authenticated and (current_user.is_admin or case.reported_by == current_user.id)


def band(sim):
    """Turn a cosine similarity into a plain-language band for the UI."""
    c = current_app.config
    if sim >= c["SIM_STRONG"]:
        return {"key": "strong", "label": "Strong match"}
    if sim >= c["SIM_PROBABLE"]:
        return {"key": "probable", "label": "Probable match"}
    return {"key": "lead", "label": "Weak lead"}


@bp.app_template_global()
def gauge(sim):
    """0-100 width for the similarity bar (0.15 -> 0, 0.70 -> 100)."""
    return int(max(0, min(100, (sim - 0.15) / 0.55 * 100)))


@bp.app_template_global()
def band_of(sim):
    return band(sim)


@bp.app_template_filter("ago")
def ago(dt):
    if not dt:
        return ""
    s = (datetime.utcnow() - dt).total_seconds()
    if s < 3600:
        return f"{max(1, int(s // 60))} min ago"
    if s < 86400:
        return f"{int(s // 3600)} h ago"
    if s < 86400 * 30:
        return f"{int(s // 86400)} d ago"
    return dt.strftime("%d %b %Y")


def safe_next(target):
    if target and urlparse(target).netloc == "" and target.startswith("/") and not target.startswith("//"):
        return target
    return url_for(".dashboard")


# ---------------------------------------------------------------- public pages
@bp.route("/")
def index():
    total = Case.query.filter_by(is_demo=False).count()
    found = Case.query.filter_by(is_demo=False, status="found").count()
    return render_template("index.html", total=total, found=found, missing=total - found)


@bp.route("/how-it-works")
def about():
    return render_template("about.html")


# ---------------------------------------------------------------- auth
@bp.route("/login", methods=["GET", "POST"])
@limiter.limit("10/minute", methods=["POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for(".dashboard"))
    if request.method == "POST":
        ident = request.form.get("username", "").strip()
        user = User.query.filter((User.username == ident) | (User.email == ident.lower())).first()
        if user and user.check_password(request.form.get("password", "")):
            login_user(user)
            return redirect(safe_next(request.args.get("next")))
        flash("Wrong username or password.", "error")
    return render_template("login.html")


@bp.route("/register", methods=["GET", "POST"])
@limiter.limit("6/hour", methods=["POST"])
def register():
    if request.method == "POST":
        u = request.form.get("username", "").strip()
        e = request.form.get("email", "").strip().lower()
        p = request.form.get("password", "")
        errs = []
        if not re.fullmatch(r"[A-Za-z0-9_.-]{3,30}", u):
            errs.append("Username: 3–30 letters, numbers, dot, dash or underscore.")
        if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", e):
            errs.append("Enter a valid email address.")
        if len(p) < 8:
            errs.append("Password needs at least 8 characters.")
        if User.query.filter((User.username == u) | (User.email == e)).first():
            errs.append("That username or email is already registered.")
        if errs:
            for m in errs:
                flash(m, "error")
            return render_template("register.html", form=request.form)
        user = User(username=u, email=e)
        user.set_password(p)
        db.session.add(user)
        db.session.commit()
        login_user(user)
        flash("Welcome. Your account is ready.", "success")
        return redirect(url_for(".dashboard"))
    return render_template("register.html", form={})


@bp.route("/logout")
@login_required
def logout():
    logout_user()
    return redirect(url_for(".index"))


# ---------------------------------------------------------------- dashboard + cases
@bp.route("/dashboard")
@login_required
def dashboard():
    mine = Case.query.filter_by(reported_by=current_user.id).order_by(Case.created_at.desc()).all()
    ids = [c.id for c in mine]
    tips = Tip.query.filter(Tip.case_id.in_(ids)).order_by(Tip.created_at.desc()).limit(5).all() if ids else []
    searches = SearchLog.query.filter_by(user_id=current_user.id).order_by(SearchLog.created_at.desc()).limit(5).all()
    stats = {"total": len(mine), "active": sum(c.status == "missing" for c in mine),
             "found": sum(c.status == "found" for c in mine), "tips": len(tips)}
    return render_template("dashboard.html", cases=mine[:6], stats=stats, tips=tips, searches=searches)


@bp.route("/cases")
@login_required
def cases():
    q = Case.query if current_user.is_admin else Case.query.filter_by(reported_by=current_user.id)
    status = request.args.get("status")
    if status in ("missing", "found"):
        q = q.filter_by(status=status)
    term = request.args.get("q", "").strip()
    if term:
        q = q.filter(Case.name.ilike(f"%{term}%"))
    return render_template("cases.html", cases=q.order_by(Case.created_at.desc()).all(), status=status, term=term)


@bp.route("/cases/<int:case_id>")
@login_required
def case_detail(case_id):
    case = db.session.get(Case, case_id) or abort(404)
    return render_template("case_detail.html", case=case, manage=can_manage(case), methods=METHODS,
                           method_labels=METHOD_LABELS)


@bp.route("/photo/<int:pid>")
@login_required
def photo(pid):
    p = db.session.get(CasePhoto, pid) or abort(404)
    return Response(p.data, mimetype="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})


def _validate_case_form(f):
    errs, d = [], {}
    d["name"] = f.get("name", "").strip()[:100]
    d["gender"] = f.get("gender", "")
    d["state"] = f.get("state", "")
    d["location"] = f.get("location", "").strip()[:200]
    d["description"] = f.get("description", "").strip()[:1500]
    d["features"] = f.get("features", "").strip()[:800]
    d["contact_name"] = f.get("contact_name", "").strip()[:100]
    d["contact_phone"] = f.get("contact_phone", "").strip()[:25]
    d["contact_email"] = f.get("contact_email", "").strip()[:120]
    if not d["name"]:
        errs.append("Enter the child's name.")
    try:
        d["age"] = int(f.get("age", ""))
        if not 0 <= d["age"] <= current_app.config["MAX_AGE"]:
            errs.append(f"Age must be between 0 and {current_app.config['MAX_AGE']}.")
    except ValueError:
        errs.append("Enter the age as a number.")
    if d["gender"] not in GENDERS:
        errs.append("Choose a gender.")
    if d["state"] not in STATES:
        errs.append("Choose a state.")
    if not d["location"]:
        errs.append("Enter where the child was last seen.")
    try:
        d["last_seen_date"] = datetime.strptime(f.get("last_seen_date", ""), "%Y-%m-%d")
        if d["last_seen_date"] > datetime.utcnow():
            errs.append("The last-seen date cannot be in the future.")
    except ValueError:
        errs.append("Enter the last-seen date.")
    digits = re.sub(r"\D", "", d["contact_phone"])
    if not 7 <= len(digits) <= 15:
        errs.append("Enter a contact phone number the family can be reached on.")
    if d["contact_email"] and not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", d["contact_email"]):
        errs.append("The contact email does not look right.")
    if not d["contact_name"]:
        errs.append("Enter the contact person's name.")
    return d, errs


@bp.route("/report", methods=["GET", "POST"])
@login_required
def report():
    if request.method == "POST":
        data, errs = _validate_case_form(request.form)
        photos = []
        files = [f for f in request.files.getlist("photos") if f and f.filename][: current_app.config["MAX_PHOTOS_PER_CASE"]]
        if not files:
            errs.append("Add at least one clear photo of the child's face.")
        engine = get_engine()
        for f in files:
            try:
                bgr, jpeg = load_upload(f)
            except ImageError as e:
                errs.append(f"{f.filename}: {e}")
                continue
            emb, info = engine.analyze(bgr)
            if emb is None:
                errs.append(f"{f.filename}: {info['reason']}")
                continue
            photos.append(CasePhoto(data=jpeg, embedding=emb.tobytes(), det_score=info["det_score"]))
        if files and not photos and not any(e.startswith(files[0].filename) for e in errs):
            errs.append("None of the photos could be used.")
        if errs:
            for m in errs:
                flash(m, "error")
            return render_template("report.html", form=request.form, states=STATES, genders=GENDERS), 400
        case = Case(**data, reported_by=current_user.id, photos=photos)
        case.events.append(CaseEvent(kind="reported", text="Case reported"))
        db.session.add(case)
        db.session.commit()
        flash("Case saved. It is now searchable by photo and description.", "success")
        return redirect(url_for(".case_detail", case_id=case.id))
    return render_template("report.html", form={}, states=STATES, genders=GENDERS)


@bp.post("/api/check-face")
@login_required
@limiter.limit("40/minute")
def check_face():
    try:
        bgr, _ = load_upload(request.files.get("image"))
    except ImageError as e:
        return jsonify(ok=False, reason=str(e)), 200
    emb, info = get_engine().analyze(bgr)
    h, w = bgr.shape[:2]
    resp = {"ok": emb is not None, "reason": info.get("reason"), "note": info.get("note")}
    if "box" in info:
        x1, y1, x2, y2 = info["box"]
        resp["box"] = [x1 / w, y1 / h, (x2 - x1) / w, (y2 - y1) / h]
        resp["quality"] = min(100, int(info["det_score"] * 100))
    return jsonify(resp)


@bp.post("/cases/<int:case_id>/resolve")
@login_required
def resolve(case_id):
    case = db.session.get(Case, case_id) or abort(404)
    if not can_manage(case):
        abort(403)
    method = request.form.get("method")
    if method not in dict(METHODS):
        flash("Choose how the child was found.", "error")
        return redirect(url_for(".case_detail", case_id=case.id))
    case.status, case.found_at, case.resolution_method = "found", datetime.utcnow(), method
    case.resolution_note = request.form.get("note", "").strip()[:300]
    if method == "face_search":
        # The best unreviewed suggestion for this case becomes a confirmed match: real accuracy data.
        c = (MatchCandidate.query.filter_by(case_id=case.id, feedback=None)
             .order_by(MatchCandidate.similarity.desc()).first())
        if c:
            c.feedback, c.feedback_at = "confirmed", datetime.utcnow()
    case.events.append(CaseEvent(kind="found", text=f"Marked found: {METHOD_LABELS.get(method, method)}"))
    db.session.commit()
    flash("Marked as found. The dashboard now includes this resolution.", "success")
    return redirect(url_for(".case_detail", case_id=case.id))


@bp.post("/cases/<int:case_id>/reopen")
@login_required
def reopen(case_id):
    case = db.session.get(Case, case_id) or abort(404)
    if not can_manage(case):
        abort(403)
    case.status, case.found_at, case.resolution_method, case.resolution_note = "missing", None, None, None
    case.events.append(CaseEvent(kind="note", text="Case reopened"))
    db.session.commit()
    flash("Case reopened.", "success")
    return redirect(url_for(".case_detail", case_id=case.id))


@bp.post("/cases/<int:case_id>/delete")
@login_required
def delete_case(case_id):
    case = db.session.get(Case, case_id) or abort(404)
    if not can_manage(case):
        abort(403)
    MatchCandidate.query.filter_by(case_id=case.id).delete()
    db.session.delete(case)
    db.session.commit()
    flash("Case and its photos were deleted.", "success")
    return redirect(url_for(".cases"))


@bp.post("/cases/<int:case_id>/tip")
@login_required
@limiter.limit("10/hour")
def send_tip(case_id):
    case = db.session.get(Case, case_id) or abort(404)
    msg = request.form.get("message", "").strip()[:1000]
    if len(msg) < 10:
        flash("Write a few words about where and when you saw the child.", "error")
        return redirect(url_for(".case_detail", case_id=case.id))
    db.session.add(Tip(case_id=case.id, from_user=current_user.id, message=msg,
                       contact=request.form.get("contact", "").strip()[:150]))
    case.events.append(CaseEvent(kind="tip", text="A tip was sent to the family"))
    db.session.commit()
    flash("Your message was sent to the family. Thank you.", "success")
    return redirect(url_for(".case_detail", case_id=case.id))


# ---------------------------------------------------------------- search
@bp.route("/search")
@login_required
def search():
    return render_template("search.html", tab=request.args.get("tab", "photo"))


@bp.post("/search/photo")
@login_required
@limiter.limit("20/minute")
def search_photo():
    try:
        bgr, jpeg = load_upload(request.files.get("image"))
    except ImageError as e:
        flash(str(e), "error")
        return redirect(url_for(".search"))
    emb, info = get_engine().analyze(bgr)
    if emb is None:
        flash(info["reason"], "error")
        return redirect(url_for(".search"))

    rows = (db.session.query(CasePhoto.case_id, CasePhoto.embedding).join(Case, Case.id == CasePhoto.case_id)
            .filter(Case.status == "missing", CasePhoto.embedding.isnot(None)).all())
    best = {}
    if rows:
        mat = np.stack([np.frombuffer(r[1], dtype=np.float32) for r in rows])
        sims = mat @ emb
        for (cid, _), s in zip(rows, sims):
            best[cid] = max(best.get(cid, -1.0), float(s))
    cfg = current_app.config
    ranked = sorted(((cid, s) for cid, s in best.items() if s >= cfg["SIM_LEAD"]), key=lambda t: -t[1])[: cfg["SEARCH_TOP_K"]]

    log = SearchLog(user_id=current_user.id, kind="photo", n_results=len(ranked),
                    top_score=ranked[0][1] if ranked else None)
    for i, (cid, s) in enumerate(ranked, 1):
        log.candidates.append(MatchCandidate(case_id=cid, rank=i, similarity=s))
    db.session.add(log)
    db.session.commit()
    return render_template("results.html", kind="photo", log=log, compared=len(rows), cases_compared=len(best),
                           query_img=thumb_data_uri(jpeg), note=info.get("note"))


@bp.post("/search/text")
@login_required
@limiter.limit("30/minute")
def search_text_route():
    q = request.form.get("q", "").strip()[:200]
    if len(q) < 3:
        flash("Type at least a few words, for example “scar on left cheek, red school bag”.", "error")
        return redirect(url_for(".search", tab="text"))
    hits = search_text(q)
    log = SearchLog(user_id=current_user.id, kind="text", query_text=q, n_results=len(hits),
                    top_score=hits[0][1] if hits else None)
    db.session.add(log)
    db.session.commit()
    return render_template("results.html", kind="text", log=log, hits=hits, query=q)


@bp.post("/matches/<int:mid>/feedback")
@login_required
def match_feedback(mid):
    m = db.session.get(MatchCandidate, mid) or abort(404)
    if m.search.user_id != current_user.id and not current_user.is_admin:
        abort(403)
    value = (request.get_json(silent=True) or {}).get("value")
    if value not in ("confirmed", "rejected", "clear"):
        abort(400)
    m.feedback = None if value == "clear" else value
    m.feedback_at = datetime.utcnow() if m.feedback else None
    db.session.commit()
    return jsonify(ok=True, value=m.feedback)


# ---------------------------------------------------------------- analytics + export
@bp.route("/analytics")
@login_required
def analytics():
    has_demo = Case.query.filter_by(is_demo=True).count() > 0
    include_demo = request.args.get("demo") == "1" and has_demo
    return render_template("analytics.html", d=build_analytics(include_demo), has_demo=has_demo,
                           include_demo=include_demo)


def _export_frame(include_demo):
    q = Case.query if include_demo else Case.query.filter_by(is_demo=False)
    # Privacy: names, contacts and photos are deliberately left out of exports.
    return pd.DataFrame([{"case_id": c.id, "age": c.age, "age_group": c.age_group, "gender": c.gender, "state": c.state,
                          "status": c.status, "reported_at": c.created_at, "found_at": c.found_at,
                          "hours_to_resolve": round(c.hours_to_resolve, 1) if c.hours_to_resolve is not None else None,
                          "resolution_method": c.resolution_method} for c in q.all()])


@bp.route("/export/cases.csv")
@login_required
def export_csv():
    df = _export_frame(request.args.get("demo") == "1")
    return Response(df.to_csv(index=False), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=cases_anonymised.csv"})


@bp.route("/export/report.xlsx")
@login_required
def export_xlsx():
    inc = request.args.get("demo") == "1"
    d, df, buf = build_analytics(inc), _export_frame(inc), io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        if not d["empty"]:
            pd.DataFrame([{"metric": k, "value": v} for k, v in {
                "total cases": d["kpi"]["total"], "found": d["kpi"]["found"], "recovery rate %": d["kpi"]["overall"]["rate"],
                "median hours to resolve": d["kpi"]["median_hours"]}.items()]).to_excel(xw, sheet_name="Summary", index=False)
            pd.DataFrame(d["by_age"]).to_excel(xw, sheet_name="By age", index=False)
            pd.DataFrame(d["by_state"]).to_excel(xw, sheet_name="By state", index=False)
            pd.DataFrame(d["monthly"]).to_excel(xw, sheet_name="Monthly", index=False)
        df.to_excel(xw, sheet_name="Cases", index=False)
    return Response(buf.getvalue(), mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    headers={"Content-Disposition": "attachment; filename=analytics_report.xlsx"})
