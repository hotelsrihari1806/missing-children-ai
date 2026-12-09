"""End-to-end smoke test: report -> photo search -> feedback -> resolve -> analytics.
Needs scikit-image only for a public-domain sample face (pip install scikit-image)."""
import io
import os
import re
import tempfile

import pytest

skimage = pytest.importorskip("skimage")
os.environ["DATABASE_URL"] = "sqlite:///" + os.path.join(tempfile.mkdtemp(), "test.db")
os.environ["SECRET_KEY"] = "test"

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from skimage import data  # noqa: E402

from app import create_app  # noqa: E402
from extensions import limiter  # noqa: E402


def jpeg(arr_rgb):
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2BGR))
    return io.BytesIO(buf.tobytes())


@pytest.fixture(scope="module")
def client():
    app = create_app({"TESTING": True})
    limiter.enabled = False
    return app.test_client()


def token(client, path="/login"):
    html = client.get(path).get_data(as_text=True)
    return re.search(r'name="csrf" content="([0-9a-f]+)"', html).group(1)


def test_full_flow(client):
    assert client.get("/").status_code == 200
    # CSRF is enforced
    assert client.post("/login", data={"username": "x", "password": "y"}).status_code == 400

    t = token(client, "/register")
    r = client.post("/register", data={"_csrf": t, "username": "asha", "email": "asha@example.com", "password": "longenough1"})
    assert r.status_code == 302

    face = data.astronaut()
    t = token(client, "/report")
    form = {"_csrf": t, "name": "Test Child", "age": "9", "gender": "Female", "last_seen_date": "2026-11-01",
            "state": "Telangana", "location": "Kukatpally", "description": "red school bag", "features": "scar on left cheek",
            "contact_name": "Parent", "contact_phone": "9876543210", "photos": (jpeg(face), "a.jpg")}
    r = client.post("/report", data=form, content_type="multipart/form-data")
    assert r.status_code == 302, r.get_data(as_text=True)[:500]

    # a different-looking photo of the same face (mirrored, darker) should rank first and be strong
    variant = cv2.flip((face * 0.7).astype(np.uint8), 1)
    r = client.post("/search/photo", data={"_csrf": t, "image": (jpeg(variant), "q.jpg")}, content_type="multipart/form-data")
    html = r.get_data(as_text=True)
    assert r.status_code == 200 and "Strong match" in html and "Test Child" in html

    # a photo without a face is rejected politely
    r = client.post("/search/photo", data={"_csrf": t, "image": (jpeg(data.cat()), "cat.jpg")}, content_type="multipart/form-data")
    assert r.status_code == 302

    # face check API
    r = client.post("/api/check-face", data={"image": (jpeg(face), "a.jpg")}, content_type="multipart/form-data", headers={"X-CSRF-Token": t})
    assert r.get_json()["ok"] is True

    # feedback then resolve
    m = re.search(r'data-id="(\d+)"', html).group(1)
    assert client.post(f"/matches/{m}/feedback", json={"value": "confirmed"}, headers={"X-CSRF-Token": t}).get_json()["value"] == "confirmed"
    assert client.post("/search/text", data={"_csrf": t, "q": "scar left cheek red bag"}).status_code == 200
    r = client.post("/cases/1/resolve", data={"_csrf": t, "method": "face_search"})
    assert r.status_code == 302

    page = client.get("/analytics").get_data(as_text=True)
    assert "100.0%" in page or "recovery rate" in page
    assert client.get("/export/cases.csv").status_code == 200
    assert client.get("/export/report.xlsx").status_code == 200


def test_access_control_and_demo(client):
    # second user cannot manage someone else's case, but can send a tip
    c2 = create_app({"TESTING": True}).test_client()
    t = token(c2, "/register")
    c2.post("/register", data={"_csrf": t, "username": "ravi", "email": "ravi@example.com", "password": "longenough1"})
    t = token(c2, "/search")
    assert c2.post("/cases/1/delete", data={"_csrf": t}).status_code == 403
    assert c2.post("/cases/1/tip", data={"_csrf": t, "message": "Saw her near the bus stop."}).status_code == 302
    assert "Family contact" not in c2.get("/cases/1").get_data(as_text=True)

    from app import app as _a  # noqa
    from seed import seed_demo
    ap = create_app({"TESTING": True})
    with ap.app_context():
        seed_demo(60)
    cl = ap.test_client()
    t = token(cl, "/register")
    cl.post("/register", data={"_csrf": t, "username": "demo", "email": "d@example.com", "password": "longenough1"})
    r = cl.get("/analytics?demo=1")
    assert r.status_code == 200 and "Include demo data" not in r.get_data(as_text=True) and "Hide demo data" in r.get_data(as_text=True)
