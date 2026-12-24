
import pandas as pd
import csv
import os
from src.retrieval.search_engine import SearchEngine
queries = pd.read_csv("data/evaluation/queries.csv")

engine = SearchEngine('data/processed/corpus.jsonl', cache_path="data/processed/embeddings.npy")
query = queries.iloc[0]["query"]
q, results = engine.search(query, mode="fused", k=50)

# print(q)
# print (len(results))
# print (results)

judged = set()
if os.path.exists("data/evaluation/qrels.csv"):
    with open("data/evaluation/qrels.csv", "r", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            judged.add((row["query_id"], row["doc_id"]))



for i, result in enumerate(results, start=1):
    index = result["doc_index"]
    document = engine.docs[index]
    if (queries.iloc[0]["query_id"], document["arxiv_id"]) in judged:
        continue
    print(f"Document: {i}/{len(results)}")
    print("Query:", query)
    print("Title:", document["title"])
    print("Abstract:", document["abstract"])
    while True:
        judgment = input("Enter judgment (1/0/s): ")
        if judgment in ["1", "0", "s"]:
            break
        else:
            print("Invalid input. Please enter 1, 0, or s.")

    if judgment == "s":
        print("Skipping this document.")
        continue 

    row = {
    "query_id": queries.iloc[0]["query_id"],
    "doc_id": document["arxiv_id"],
    "relevance": int(judgment)
    }

    with open("data/evaluation/qrels.csv", "a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=row.keys())

        if file.tell() == 0:
            writer.writeheader()

        writer.writerow(row)

   ##############################################################
        writer.writerow(row)
        judged.add((row["query_id"], row["doc_id"]))