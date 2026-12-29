import pandas as pd
import csv
import os
from src.retrieval.search_engine import SearchEngine

queries = pd.read_csv("data/evaluation/queries.csv")

engine = SearchEngine(
    "data/processed/corpus.jsonl",
    cache_path="data/processed/embeddings.npy"
)

# Load previously judged documents
judged = set()

if os.path.exists("data/evaluation/qrels.csv"):
    with open("data/evaluation/qrels.csv", "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            judged.add((row["query_id"], row["doc_id"]))

candidates = []

# Loop through all 20 queries
for _, row in queries.iterrows():

    query_id = row["query_id"]
    query = row["query"]

    q, results = engine.search(query, mode="fused", k=50)

    count = 0

    for result in results:

        index = result["doc_index"]
        document = engine.docs[index]

        # Skip previously judged documents
        if (query_id, document["arxiv_id"]) in judged:
            continue

        candidates.append({
            "query_id": query_id,
            "query": query,
            "doc_id": document["arxiv_id"],
            "title": document["title"],
            "abstract": document["abstract"]
        })

        count += 1

    print(f"{query_id}: {count} documents exported")

# Save candidates
df = pd.DataFrame(candidates, columns=[
    "query_id", "query", "doc_id", "title", "abstract"
])

df.drop_duplicates(subset=["query_id", "doc_id"], inplace=True)

df.to_csv("data/evaluation/candidates.csv", index=False)

print("Total candidates:", len(df))
print("Export completed successfully.")