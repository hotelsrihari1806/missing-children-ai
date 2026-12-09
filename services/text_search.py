from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from models import Case


def search_text(query, top_k=8, include_found=True):
    """TF-IDF ranking over name, description, features, place and gender.
    Rebuilt per query: fine for thousands of cases, and always up to date."""
    q = Case.query
    if not include_found:
        q = q.filter_by(status="missing")
    cases = q.all()
    if not cases or not query.strip():
        return []
    docs = [f"{c.name} {c.description} {c.features} {c.location} {c.state} {c.gender} age {c.age}" for c in cases]
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    try:
        matrix = vec.fit_transform(docs)
    except ValueError:      # only stop-words in the corpus
        return []
    sims = cosine_similarity(vec.transform([query]), matrix).ravel()
    order = sims.argsort()[::-1][:top_k]
    return [(cases[i], float(sims[i])) for i in order if sims[i] > 0.05]
