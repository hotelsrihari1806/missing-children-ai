import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:      # python-dotenv is optional
    pass

BASE_DIR = os.path.abspath(os.path.dirname(__file__))


def _database_url():
    url = os.environ.get("DATABASE_URL")
    if not url:
        os.makedirs(os.path.join(BASE_DIR, "instance"), exist_ok=True)
        return "sqlite:///" + os.path.join(BASE_DIR, "instance", "app.db")
    # Some hosts still hand out the old "postgres://" scheme.
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql://", 1)
    return url


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY")  # create_app() generates a temporary one for local dev
    SQLALCHEMY_DATABASE_URI = _database_url()
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    SQLALCHEMY_ENGINE_OPTIONS = {"pool_pre_ping": True, "pool_recycle": 280}
    MAX_CONTENT_LENGTH = 12 * 1024 * 1024          # whole request
    MAX_PHOTOS_PER_CASE = 3
    MAX_AGE = 25
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = os.environ.get("SESSION_SAMESITE", "Lax")
    SESSION_COOKIE_SECURE = os.environ.get("SESSION_SECURE", "0") == "1"
    PERMANENT_SESSION_LIFETIME = 60 * 60 * 8

    # Face-similarity bands (cosine similarity of ArcFace embeddings).
    # Cross-age comparisons score lower, so the lowest band is a "weak lead" for humans to review.
    SIM_STRONG = 0.50
    SIM_PROBABLE = 0.38
    SIM_LEAD = 0.28
    SEARCH_TOP_K = 5

    ADMIN_USERNAME = os.environ.get("ADMIN_USERNAME")
    ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD")
    ADMIN_EMAIL = os.environ.get("ADMIN_EMAIL", "admin@example.com")
