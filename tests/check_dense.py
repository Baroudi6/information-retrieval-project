import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from src.retrieval.search_engine import SearchEngine

engine = SearchEngine(
    "data/processed/corpus.jsonl",
    cache_path="data/processed/embeddings.npy"
)

dense = engine.dense

# Check embedding normalization
norms = np.linalg.norm(dense.embeddings, axis=1)

print("Embedding shape:", dense.embeddings.shape)
print("Minimum norm:", norms.min())
print("Maximum norm:", norms.max())

queries = [
    "homomorphic encryption",
    "post quantum cryptography",
    "access control policies",
    "fuly homomorfik encrption",
    "pot qoantom crypogrphi",
    "slkajfdyfoiek",
    "l;skajfihtljahdlkkkh",
    "asdasdasdasd",
    "how to cook pizza",
    "football world cup"
]

for query in queries:

    q, results = engine.search(query, mode="dense", k=5)

    query_vector = dense.model.encode(
        [q["text"]],
        normalize_embeddings=True
    )

    scores = cosine_similarity(
        query_vector, dense.embeddings
    )[0]

    print("\nQuery:", query)
    print("Processed:", q["text"])
    print("Maximum similarity:", round(float(scores.max()), 4))
    print("Average similarity:", round(float(scores.mean()), 4))
    print("Top 5:", [round(r["score"], 4) for r in results])

    print("Calculations match:",
          np.allclose(
              scores,
              dense.embeddings @ query_vector[0],
              atol=1e-6
          ))

import pandas as pd

queries_df = pd.read_csv("data/evaluation/queries.csv")

threshold = 0.30

for _, row in queries_df.iterrows():

    q, results = engine.search(
        row["query"], mode="dense", k=1
    )

    score = results[0]["score"] if results else 0

    status = "PASS" if score >= threshold else "REJECTED"

    print(f"{row['query_id']} | {score:.4f} | {status}")