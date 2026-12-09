from datetime import datetime
import numpy as np
from flask_login import UserMixin
from werkzeug.security import generate_password_hash, check_password_hash
from extensions import db

AGE_BINS = [(0, 5, "0–5"), (6, 10, "6–10"), (11, 15, "11–15"), (16, 18, "16–18"), (19, 200, "19+")]


def age_group(age):
    for lo, hi, label in AGE_BINS:
        if age is not None and lo <= age <= hi:
            return label
    return "Unknown"


class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(40), unique=True, nullable=False, index=True)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(10), default="user", nullable=False)   # user | admin
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def set_password(self, pw):
        self.password_hash = generate_password_hash(pw)

    def check_password(self, pw):
        return check_password_hash(self.password_hash, pw)

    @property
    def is_admin(self):
        return self.role == "admin"


class Case(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    age = db.Column(db.Integer, nullable=False)                  # age when last seen
    gender = db.Column(db.String(10), nullable=False)
    last_seen_date = db.Column(db.DateTime, nullable=False)
    state = db.Column(db.String(60), nullable=False, index=True)
    location = db.Column(db.String(200), nullable=False)
    description = db.Column(db.Text, default="")
    features = db.Column(db.Text, default="")
    contact_name = db.Column(db.String(100))
    contact_phone = db.Column(db.String(25))
    contact_email = db.Column(db.String(120))
    status = db.Column(db.String(10), default="missing", nullable=False, index=True)   # missing | found
    reported_by = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow, nullable=False)
    found_at = db.Column(db.DateTime)
    resolution_method = db.Column(db.String(30))     # face_search | text_search | public_tip | police | family | other
    resolution_note = db.Column(db.Text)
    is_demo = db.Column(db.Boolean, default=False, nullable=False)

    photos = db.relationship("CasePhoto", backref="case", cascade="all, delete-orphan")
    events = db.relationship("CaseEvent", backref="case", cascade="all, delete-orphan", order_by="CaseEvent.created_at")
    tips = db.relationship("Tip", backref="case", cascade="all, delete-orphan", order_by="Tip.created_at.desc()")
    reporter = db.relationship("User", foreign_keys=[reported_by])

    @property
    def age_group(self):
        return age_group(self.age)

    @property
    def hours_to_resolve(self):
        """Hours between the report being filed and the case being closed."""
        if self.found_at and self.created_at:
            return max(0.0, (self.found_at - self.created_at).total_seconds() / 3600)
        return None

    @property
    def days_missing(self):
        end = self.found_at or datetime.utcnow()
        return max(0, (end - self.last_seen_date).days)


class CasePhoto(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    case_id = db.Column(db.Integer, db.ForeignKey("case.id"), nullable=False, index=True)
    data = db.Column(db.LargeBinary, nullable=False)          # resized JPEG (kept in the DB so free hosts need no disk)
    embedding = db.Column(db.LargeBinary)                     # 512 x float32 ArcFace embedding
    det_score = db.Column(db.Float)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

    def vector(self):
        return np.frombuffer(self.embedding, dtype=np.float32) if self.embedding else None


class CaseEvent(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    case_id = db.Column(db.Integer, db.ForeignKey("case.id"), nullable=False, index=True)
    kind = db.Column(db.String(20), nullable=False)           # reported | tip | found | note
    text = db.Column(db.String(300), default="")
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class Tip(db.Model):
    """A message from a signed-in user to the family. Keeps contact details private."""
    id = db.Column(db.Integer, primary_key=True)
    case_id = db.Column(db.Integer, db.ForeignKey("case.id"), nullable=False, index=True)
    from_user = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    message = db.Column(db.Text, nullable=False)
    contact = db.Column(db.String(150))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    sender = db.relationship("User", foreign_keys=[from_user])


class SearchLog(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"))
    kind = db.Column(db.String(10), nullable=False)           # photo | text
    query_text = db.Column(db.String(200))
    top_score = db.Column(db.Float)
    n_results = db.Column(db.Integer, default=0)
    is_demo = db.Column(db.Boolean, default=False, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    candidates = db.relationship("MatchCandidate", backref="search", cascade="all, delete-orphan",
                                 order_by="MatchCandidate.rank")


class MatchCandidate(db.Model):
    """One suggested match. `feedback` is what a human decided; it feeds the accuracy dashboard."""
    id = db.Column(db.Integer, primary_key=True)
    search_id = db.Column(db.Integer, db.ForeignKey("search_log.id"), nullable=False, index=True)
    case_id = db.Column(db.Integer, db.ForeignKey("case.id"), nullable=False, index=True)
    rank = db.Column(db.Integer, nullable=False)
    similarity = db.Column(db.Float, nullable=False)
    feedback = db.Column(db.String(10))                       # confirmed | rejected | None
    feedback_at = db.Column(db.DateTime)
    case = db.relationship("Case")
