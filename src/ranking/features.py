import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.retrieval.search_engine import SearchEngine
from src.ranking.feature_utils import ( term_overlap, length_ratio, term_freq )

queries = pd.read_csv("data/evaluation/queries.csv")
qrels = pd.read_csv("data/evaluation/qrels.csv")
engine = SearchEngine('data/processed/corpus.jsonl', cache_path="data/processed/embeddings.npy")


k = len(engine.docs)


documents = []

for document in engine.docs:
    documents.append(document["title"] + " " + document["abstract"])

vectorizer = TfidfVectorizer()
tf_idf = vectorizer.fit_transform(documents)

features = []
docs_by_id = {}
for document in engine.docs:
    docs_by_id[document["arxiv_id"]] = document

# Loop through all queries
for i, row in queries.iterrows():
    query_id = row["query_id"]
    query = row["query"]


    q, bm25_results = engine.search(query, mode="bm25", k=k)
    q, dense_results = engine.search(query, mode="dense", k=k)
    
    #assign scores to each doc based on the results from both search engines
    bm25_scores = {}
    for result in bm25_results:
        index = result["doc_index"]
        document = engine.docs[index]
        bm25_scores[document["arxiv_id"]] = result["score"]

    dense_scores = {}
    for result in dense_results:
        index = result["doc_index"]
        document = engine.docs[index]
        dense_scores[document["arxiv_id"]] = result["score"]

    _, fusion_results = engine.search(query, mode="fused", k=k)
    fusion_scores = {}
    for result in fusion_results:
        index = result["doc_index"]
        document = engine.docs[index]
        fusion_scores[document["arxiv_id"]] = result["score"]

    #TF-IDF scores
    query_vector = vectorizer.transform([q["text"]])
    similarities = cosine_similarity(query_vector, tf_idf)

    tfidf_scores = {}

    for i, document in enumerate(engine.docs):
        tfidf_scores[document["arxiv_id"]] = similarities[0][i]

    # Get judgments for the current query
    query_docs = qrels[qrels["query_id"] == query_id] 

    for _, judgment in query_docs.iterrows():
        doc_id = judgment["doc_id"]
        relevance = judgment["relevance"]

        document = docs_by_id[doc_id]

        title = document["title"]
        abstract = document["abstract"]
        text = title + " " + abstract

        total_overlap = term_overlap(q["text"], text)
        title_overlap = term_overlap(q["text"], title)
        abstract_overlap = term_overlap(q["text"], abstract)
        ratio = length_ratio(q["text"], text)
        frequency = term_freq(q["text"], text)

        features.append({
            "query_id": query_id, "doc_id": doc_id, "bm25_score": bm25_scores.get(doc_id, 0), "dense_score": dense_scores[doc_id], 
            "tfidf_score": tfidf_scores[doc_id], "term_overlap": total_overlap, "title_overlap": title_overlap, "abstract_overlap": abstract_overlap,
            "length_ratio": ratio, "term_frequency": frequency, "relevance": relevance , "fusion_score": fusion_scores[doc_id]})


df = pd.DataFrame(features)

df.to_csv("data/evaluation/features.csv", index=False)

print(df.shape)
print(df.head())
print(df.isnull().sum())
print(df.duplicated(["query_id", "doc_id"]).sum())