# Missing Children AI


[Click here to see the Live Demo](https://missing-children-ai-7.onrender.com)

A web app that helps families and volunteers search open missing-child reports **by photo or by description**, and a dashboard that measures **how well the search and the recovery process are actually working**.

> Built with Flask, ONNX face embeddings (ArcFace), TF-IDF text search and pandas analytics. It runs on free hosting.

## What it does

| Area | Details |
|---|---|
| Report a case | 3-step form. Each photo is checked for a usable face as it is added (live face box + quality). Up to 3 photos per child. |
| Photo search | Detects the face, converts it to a 512-number embedding, ranks open cases by cosine similarity, and shows **strong / probable / weak lead** bands. |
| Description search | TF-IDF ranking over appearance, features, place and name. |
| Human review | Every suggestion can be marked "same child" or "not the same child". |
| Close a case | Records *how* the child was found and when. Closing through photo search confirms the best suggestion. |
| Privacy | Contacts are visible only to the case owner and admins; other users send a message instead. Exports contain no names, contacts or photos. EXIF/GPS data is stripped from photos. |
| Analytics | Recovery rate with 95% intervals, median time to resolve, recovery by age / state, monthly trend, resolution methods, and **photo-search precision@1 and hit@5 from reviewer feedback**. CSV and Excel export. |

## How the numbers are computed (easy to explain)

* **Face search**: SCRFD detector → 5-point alignment → ArcFace MobileFaceNet → 512-d vector → cosine similarity (`services/face_engine.py`).
* **Recovery rate** = found ÷ reported, shown with a Wilson 95% interval so small samples are not over-claimed.
* **Time to resolve** = `found_at − created_at`, summarised by median and 90th percentile.
* **Precision@1** = share of reviewed top suggestions that a person confirmed. **Hit@5** = share of fully reviewed searches with a confirmed match in the top five.
* All of it lives in `services/analytics_service.py` (pandas) and is covered by `tests/test_app.py`.

## Run locally

```bash
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                  # then edit SECRET_KEY
flask --app app create-admin yourname you@example.com # optional admin
flask --app app seed-demo                             # optional synthetic data for the dashboard
python app.py                                         # http://127.0.0.1:5000
```

`flask --app app clear-demo` removes the synthetic data. Demo cases are flagged, have no photos, and are hidden from analytics unless you click **Include demo data**.

## Deploy for free

Free hosts wipe local disk on restart, so this app keeps **photos and embeddings inside the database**. Use a free hosted Postgres and nothing else is needed.

1. **Database**: create a free Postgres on [Neon](https://neon.tech) or [Supabase](https://supabase.com) and copy the connection string (end it with `?sslmode=require`).
2. **App host (recommended: Hugging Face Spaces, Docker)**
   * New Space → SDK **Docker**. Push this repo to it.
   * Put this block at the very top of the Space's `README.md`:
     ```
     ---
     title: Missing Children AI
     sdk: docker
     app_port: 7860
     ---
     ```
   * Space → Settings → *Variables and secrets*: add `SECRET_KEY`, `DATABASE_URL`, `ADMIN_USERNAME`, `ADMIN_PASSWORD`, `SESSION_SECURE=1`.
   * Open the direct `*.hf.space` URL (cookies can be blocked inside the huggingface.co iframe).
3. **Alternative: Render** (Python web service): build `pip install -r requirements.txt`, start `gunicorn app:app --workers 1 --threads 4 --timeout 120`, same environment variables. Free instances sleep when idle and have little RAM, so Hugging Face is the safer choice for the face model.

Free-tier limits change, so check each provider's current limits before you rely on them. Keep gunicorn at **one worker** so the model is loaded once.

## Project layout

```
app.py                 app factory, CSRF, CLI commands
routes.py              pages, auth, search, analytics, export
models.py              User, Case, CasePhoto, SearchLog, MatchCandidate, Tip, CaseEvent
services/face_engine.py        detection + embeddings (ONNX Runtime, CPU)
services/analytics_service.py  every dashboard metric (pandas)
services/text_search.py        TF-IDF description search
face_models/           det_500m.onnx, w600k_mbf.onnx  (≈16 MB)
seed.py                synthetic demo data
tests/test_app.py      end-to-end test: report → search → feedback → close → analytics
```

## Honest limits

* Faces change a lot from early childhood to the teens. A years-old photo scores lower than a recent one, which is why weak leads are shown for human review. **A match is never proof of identity.**
* The old "age progression" (a blur filter) was removed because it did not age a face. Real age progression needs a generative model; it is a good future extension.
* The bands in `config.py` (`SIM_STRONG`, `SIM_PROBABLE`, `SIM_LEAD`) are starting values. The accuracy section of the dashboard tells you whether to move them once reviewers have rated enough results.
* The face models come from the InsightFace model zoo (`buffalo_s`), which is licensed for **non-commercial research use**. That fits a student or portfolio project; check the licence before any commercial use.
* Handling real children's data carries legal duties. Before real families use this, add a privacy policy, work with the relevant authorities or an NGO, and rotate all secrets.

## Resume / project-section summary

> **Missing Children AI**: Flask web app that matches photos of found children against open missing-person reports using ArcFace face embeddings (ONNX), with TF-IDF description search, a reviewer-feedback loop, and a pandas analytics dashboard reporting recovery rate (Wilson intervals), time-to-resolution and search precision. Deployed on free tiers (Hugging Face Spaces + Postgres), with CSRF protection, rate limiting, role-based access and privacy-preserving exports.
