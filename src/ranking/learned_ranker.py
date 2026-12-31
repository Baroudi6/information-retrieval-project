import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.ranking.feature_utils import ( term_overlap, length_ratio, term_freq)

class LearnedRanker:

    def __init__(self, engine):
        self.engine = engine

        self.model = joblib.load("models/naive_bayes.pkl")
        self.scaler = joblib.load("models/scaler.pkl")
        self.feature_names = joblib.load("models/features.pkl")

        documents = []

        for document in self.engine.docs:
            documents.append(
                document["title"] + " " + document["abstract"]
            )

        self.vectorizer = TfidfVectorizer()
        self.tf_idf = self.vectorizer.fit_transform(documents)

    def search(self, query, mode="learned", k=10):

        n = len(self.engine.docs)

            # Retrieve Phase 1 scores
        q, bm25_results = self.engine.search(query, mode="bm25", k=n)

        _, dense_results = self.engine.search(query, mode="dense", k=n)

        _, fusion_results = self.engine.search(query, mode="fused", k=50)

        if not fusion_results:
            return q, []

            # Store scores by document index
        bm25_scores = {}
        dense_scores = {}

        for result in bm25_results:
            bm25_scores[result["doc_index"]] = result["score"]

        for result in dense_results:
            dense_scores[result["doc_index"]] = result["score"]

            # Calculate TF-IDF similarity
        query_vector = self.vectorizer.transform([q["text"]])

        similarities = cosine_similarity(query_vector, self.tf_idf)[0]

        features = []

            # Extract features for each candidate
        for fusion_rank, result in enumerate(fusion_results, start=1):
            index = result["doc_index"]
            document = self.engine.docs[index]

            title = document["title"]
            abstract = document["abstract"]
            text = title + " " + abstract

            features.append({
                    "doc_index": index,
                    "fusion_rank": fusion_rank,
                    "bm25_score": bm25_scores.get(index, 0),
                    "dense_score": dense_scores[index],
                    "tfidf_score": similarities[index],
                    "term_overlap": term_overlap(q["text"], text),
                    "title_overlap": term_overlap(q["text"], title),
                    "abstract_overlap": term_overlap(q["text"], abstract),
                    "length_ratio": length_ratio(q["text"], text),
                    "term_frequency": term_freq(q["text"], text),
                    "fusion_score": result["score"]
                })

        df = pd.DataFrame(features)

            # Apply the saved scaler and model
        X = df[self.feature_names]
        X_scaled = self.scaler.transform(X)

        df["nb_score"] = self.model.predict_proba(X_scaled)[:, 1]

            # Select ranking method
        if mode == "hybrid":
            fusion_rank = df["fusion_score"].rank(pct=True)
            nb_rank = df["nb_score"].rank(pct=True)

            df["score"] = 0.5 * fusion_rank + 0.5 * nb_rank

        else:
            df["score"] = df["nb_score"]

            # Rank documents
        df = df.sort_values(by="score", ascending=False)

        return q, df.head(k).to_dict("records")


if __name__ == "__main__":

    from src.retrieval.search_engine import SearchEngine

    engine = SearchEngine(
        "data/processed/corpus.jsonl",
        cache_path="data/processed/embeddings.npy"
    )

    ranker = LearnedRanker(engine)

    query = "homomorphic encryption"

    for mode in ["learned", "hybrid"]:

        q, results = ranker.search(query, mode=mode, k=5)

        print(f"\n{mode.upper()} RESULTS")

        for result in results:
            document = engine.docs[result["doc_index"]]

            print(f"{result['score']:.4f} - {document['title']}")