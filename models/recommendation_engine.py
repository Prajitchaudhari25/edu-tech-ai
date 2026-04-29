import csv
import math
import os
import re
from collections import Counter
from typing import Dict, List

try:
    import pandas as pd  # type: ignore
    from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore
    from sklearn.metrics.pairwise import cosine_similarity  # type: ignore
except Exception:  # pragma: no cover
    pd = None
    TfidfVectorizer = None
    cosine_similarity = None


class CourseRecommendationEngine:
    """Recommends courses using TF-IDF, with pure-Python fallback for serverless runtimes."""

    def __init__(self, dataset_path: str) -> None:
        if not os.path.exists(dataset_path):
            raise FileNotFoundError(f"Course dataset not found at: {dataset_path}")

        self.dataset_path = dataset_path
        self._use_sklearn = bool(pd is not None and TfidfVectorizer is not None and cosine_similarity is not None)

        if self._use_sklearn:
            self.df = pd.read_csv(dataset_path).fillna("")
            required_cols = {"course_id", "title", "description", "topic", "difficulty"}
            missing = required_cols.difference(self.df.columns)
            if missing:
                raise ValueError(f"Dataset missing required columns: {sorted(missing)}")

            if "tags" not in self.df.columns:
                self.df["tags"] = ""

            self.df["combined_text"] = (
                self.df["title"].astype(str)
                + " "
                + self.df["description"].astype(str)
                + " "
                + self.df["topic"].astype(str)
                + " "
                + self.df["difficulty"].astype(str)
                + " "
                + self.df["tags"].astype(str)
            )

            self.vectorizer = TfidfVectorizer(stop_words="english")
            self.course_matrix = self.vectorizer.fit_transform(self.df["combined_text"])
            self.rows = [r for r in self.df.to_dict(orient="records")]
        else:
            self.rows = self._load_rows_csv(dataset_path)

    def _load_rows_csv(self, dataset_path: str) -> List[Dict]:
        rows: List[Dict] = []
        with open(dataset_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                rows.append(
                    {
                        "course_id": str(r.get("course_id", "")),
                        "title": str(r.get("title", "")),
                        "description": str(r.get("description", "")),
                        "topic": str(r.get("topic", "")),
                        "difficulty": str(r.get("difficulty", "")),
                        "tags": str(r.get("tags", "")),
                    }
                )
        return rows

    def _tokens(self, text: str) -> List[str]:
        words = re.findall(r"[a-zA-Z0-9]+", (text or "").lower())
        stop = {
            "the",
            "a",
            "an",
            "and",
            "or",
            "in",
            "on",
            "for",
            "to",
            "with",
            "of",
            "is",
            "are",
            "by",
            "from",
        }
        return [w for w in words if len(w) > 2 and w not in stop]

    def _tfidf_fallback_scores(self, interests: str) -> List[float]:
        docs = []
        for r in self.rows:
            docs.append(
                " ".join(
                    [
                        r.get("title", ""),
                        r.get("description", ""),
                        r.get("topic", ""),
                        r.get("difficulty", ""),
                        r.get("tags", ""),
                    ]
                )
            )

        query_tokens = self._tokens(interests)
        query_count = Counter(query_tokens)
        if not query_count:
            return [0.0 for _ in docs]

        tokenized_docs = [self._tokens(d) for d in docs]
        df = Counter()
        for toks in tokenized_docs:
            for t in set(toks):
                df[t] += 1

        n_docs = max(len(tokenized_docs), 1)

        def vectorize(token_counts: Counter, total: int) -> Dict[str, float]:
            out = {}
            if total <= 0:
                return out
            for t, c in token_counts.items():
                idf = math.log((n_docs + 1) / (1 + df.get(t, 0))) + 1.0
                out[t] = (c / total) * idf
            return out

        qv = vectorize(query_count, sum(query_count.values()))

        def cosine(a: Dict[str, float], b: Dict[str, float]) -> float:
            keys = set(a.keys()) & set(b.keys())
            if not keys:
                return 0.0
            dot = sum(a[k] * b[k] for k in keys)
            ma = math.sqrt(sum(v * v for v in a.values()))
            mb = math.sqrt(sum(v * v for v in b.values()))
            if ma == 0.0 or mb == 0.0:
                return 0.0
            return dot / (ma * mb)

        scores: List[float] = []
        for toks in tokenized_docs:
            tc = Counter(toks)
            dv = vectorize(tc, sum(tc.values()))
            scores.append(cosine(qv, dv))
        return scores

    def recommend_courses(self, interests: str, top_n: int = 5) -> List[Dict]:
        if not interests or not interests.strip():
            return []

        if self._use_sklearn:
            user_vector = self.vectorizer.transform([interests])
            similarities = cosine_similarity(user_vector, self.course_matrix).flatten().tolist()
            rows = self.rows
        else:
            similarities = self._tfidf_fallback_scores(interests)
            rows = self.rows

        top_indices = sorted(range(len(similarities)), key=lambda i: similarities[i], reverse=True)[:top_n]
        recommendations: List[Dict] = []

        for idx in top_indices:
            row = rows[idx]
            recommendations.append(
                {
                    "course_id": row.get("course_id", ""),
                    "title": row.get("title", ""),
                    "topic": row.get("topic", ""),
                    "difficulty": row.get("difficulty", ""),
                    "description": row.get("description", ""),
                    "match_score": round(float(similarities[idx]) * 100, 2),
                }
            )

        return recommendations
