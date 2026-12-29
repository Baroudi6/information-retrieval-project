import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from src.evaluation.metrics import ( precision_at_k, recall_at_k, avg_precision,ndcg_at_k )
from src.retrieval.search_engine import SearchEngine
from sklearn.ensemble import RandomForestClassifier
from scipy.stats import permutation_test
df = pd.read_csv("data/evaluation/features.csv")

X = df.drop(columns=["query_id", "doc_id", "relevance"])
y = df["relevance"]

query_ids = df["query_id"].unique()

train_ids = ["Q01", "Q02", "Q04", "Q06",
             "Q09", "Q11", "Q13", "Q14",
             "Q16", "Q17", "Q18", "Q20"]
val_ids = ["Q05", "Q08", "Q12", "Q19"]
test_ids = ["Q03", "Q07", "Q10", "Q15"]

train_df = df[df["query_id"].isin(train_ids)]
val_df = df[df["query_id"].isin(val_ids)]
test_df = df[df["query_id"].isin(test_ids)]

X_train = train_df.drop(columns=["query_id", "doc_id", "relevance", "fusion_score"])
y_train = train_df["relevance"]
print(X_train.shape)
print(X_train.columns)
x_val = val_df.drop(columns=["query_id", "doc_id", "relevance", "fusion_score"])
y_val = val_df["relevance"]

x_test = test_df.drop(columns=["query_id", "doc_id", "relevance", "fusion_score"])
y_test = test_df["relevance"]

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(x_val)
X_test_scaled = scaler.transform(x_test)

lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train_scaled, y_train)
lr_p = lr_model.predict_proba(X_val_scaled) #why predict proba instead of predict? because we want to get the rank for each doc NOT only the label 1,0
lr_scores = lr_p[:, 1]


nb_model = GaussianNB()
nb_model.fit(X_train_scaled, y_train)
nb_p = nb_model.predict_proba(X_val_scaled)
nb_scores = nb_p[:, 1]

val_results = val_df[["query_id", "doc_id", "relevance"]].copy()

val_results["lr_score"] = lr_scores
val_results["nb_score"] = nb_scores

def evaluate_model(results, score_column):
    metrics = []

    for query_id, group in results.groupby("query_id"):
        ranked = group.sort_values(by=score_column, ascending=False)

        relevance = ranked["relevance"].tolist()
        metrics.append({
            "query_id": query_id,
            "precision@10": precision_at_k(relevance, k=10),
            "recall@10": recall_at_k(relevance, k=10),
            "AP": avg_precision(relevance),
            "nDCG@10": ndcg_at_k(relevance, k=10)
        })

    return pd.DataFrame(metrics)

lr_metrics = evaluate_model(val_results, "lr_score")
nb_metrics = evaluate_model(val_results, "nb_score")

print(lr_metrics)
print(nb_metrics)


lr_average = lr_metrics.mean(numeric_only=True)
nb_average = nb_metrics.mean(numeric_only=True)

comparison = pd.DataFrame({
    "Logistic Regression": lr_average,
    "Naive Bayes": nb_average
})

comparison = comparison.rename(index={"AP": "MAP"})
print(comparison)

#based on the evaluation metrics i see that naive bayes is better than logistic regression


# # Evaluate Naive Bayes on test data
# test_scores = nb_model.predict_proba(X_test_scaled)[:, 1]
# test_results = test_df[["query_id", "doc_id", "relevance"]].copy()
# test_results["nb_score"] = test_scores

# test_metrics = evaluate_model(test_results, "nb_score")

# test_average = test_metrics.mean(numeric_only=True)
# test_average = test_average.rename({"AP": "MAP"})

# print("\nNaive Bayes Test Results:")
# print(test_metrics)

# print("\nAverage Test Metrics:")
# print(test_average)

# # Save results
# test_metrics.to_csv("data/evaluation/nb_test_metrics.csv", index=False)
# test_results.to_csv("data/evaluation/nb_test_predictions.csv", index=False)

# # Phase 1 vs Phase 2 comparison

# queries = pd.read_csv("data/evaluation/queries.csv")

# engine = SearchEngine(
#     "data/processed/corpus.jsonl",
#     cache_path="data/processed/embeddings.npy"
# )

# fusion_results = []

# for query_id in test_ids:
#     query = queries.loc[
#         queries["query_id"] == query_id, "query"
#     ].iloc[0]

#     _, results = engine.search(
#         query, mode="fused", k=len(engine.docs)
#     )

#     fusion_scores = {}

#     for rank, result in enumerate(results, start=1):
#         document = engine.docs[result["doc_index"]]
#         fusion_scores[document["arxiv_id"]] = -rank

#     query_docs = test_df[test_df["query_id"] == query_id]

#     for _, row in query_docs.iterrows():
#         doc_id = row["doc_id"]

#         fusion_results.append({
#             "query_id": query_id,
#             "doc_id": doc_id,
#             "relevance": row["relevance"],
#             "fusion_score": fusion_scores[doc_id]
#         })

# fusion_df = pd.DataFrame(fusion_results)

# fusion_metrics = evaluate_model(fusion_df, "fusion_score")

# fusion_average = fusion_metrics.mean(numeric_only=True)
# fusion_average = fusion_average.rename({"AP": "MAP"})

# final_comparison = pd.DataFrame({
#     "Phase 1 (Fusion)": fusion_average,
#     "Phase 2 (Naive Bayes)": test_average
# })

# final_comparison["Difference"] = (
#     test_average - fusion_average
# )

# print("\nPhase 1 Results:")
# print(fusion_metrics)

# print("\nFinal Comparison:")
# print(final_comparison)

# fusion_metrics.to_csv(
#     "data/evaluation/fusion_test_metrics.csv", index=False
# )

# final_comparison.to_csv(
#     "data/evaluation/final_comparison.csv"
# )
##############################################################3
# Random Forest
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=5,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_scores = rf_model.predict_proba(x_val)[:, 1]

val_results["rf_score"] = rf_scores

rf_metrics = evaluate_model(val_results, "rf_score")

rf_average = rf_metrics.mean(numeric_only=True)
rf_average = rf_average.rename({"AP": "MAP"})

comparison["Random Forest"] = rf_average

print("\nRandom Forest Validation Results:")
print(rf_metrics)

print("\nAll Models Comparison:")
print(comparison)


# Paired permutation test

# def mean_difference(a, b):
#     return a.mean() - b.mean()


# metrics_list = ["precision@10", "recall@10", "AP", "nDCG@10"]

# fusion = fusion_metrics.set_index("query_id")
# nb = test_metrics.set_index("query_id")

# for metric in metrics_list:
#     phase1 = fusion.loc[test_ids, metric].to_numpy()
#     phase2 = nb.loc[test_ids, metric].to_numpy()

#     result = permutation_test(
#         (phase1, phase2),
#         mean_difference,
#         permutation_type="samples",
#         alternative="two-sided",
#         n_resamples=float("inf"),
#         vectorized=False
#     )

#     print(f"{metric}: p-value = {result.pvalue:.4f}")

# Hybrid reranking
val_results["fusion_score"] = val_df["fusion_score"]

# Convert both scores into percentile ranks per query
val_results["fusion_rank"] = val_results.groupby(
    "query_id"
)["fusion_score"].rank(pct=True)

val_results["nb_rank"] = val_results.groupby(
    "query_id"
)["nb_score"].rank(pct=True)

hybrid_comparison = {}

for alpha in [0, 0.3, 0.5, 0.7, 1]:

    val_results["hybrid_score"] = (
        alpha * val_results["fusion_rank"]
        + (1 - alpha) * val_results["nb_rank"]
    )

    hybrid_metrics = evaluate_model(
        val_results, "hybrid_score"
    )

    average = hybrid_metrics.mean(numeric_only=True)
    average = average.rename({"AP": "MAP"})

    hybrid_comparison[f"Fusion {alpha:.0%}"] = average

print("\nHybrid Reranking Comparison:")
print(pd.DataFrame(hybrid_comparison).T)

# Evaluate all three ranking methods
test_results = test_df[
    ["query_id", "doc_id", "relevance", "fusion_score"]
].copy()

test_results["nb_score"] = nb_model.predict_proba(
    X_test_scaled
)[:, 1]

test_results["fusion_rank"] = test_results.groupby(
    "query_id"
)["fusion_score"].rank(pct=True)

test_results["nb_rank"] = test_results.groupby(
    "query_id"
)["nb_score"].rank(pct=True)

# Hybrid ranking
alpha = 0.5

test_results["hybrid_score"] = (
    alpha * test_results["fusion_rank"]
    + (1 - alpha) * test_results["nb_rank"]
)

# Calculate evaluation metrics
fusion_metrics = evaluate_model(test_results, "fusion_score")
test_metrics = evaluate_model(test_results, "nb_score")
hybrid_metrics = evaluate_model(test_results, "hybrid_score")

final_comparison = pd.DataFrame({
    "Phase 1 Fusion": fusion_metrics.mean(numeric_only=True),
    "Phase 2 Naive Bayes": test_metrics.mean(numeric_only=True),
    "Hybrid": hybrid_metrics.mean(numeric_only=True)
})

final_comparison = final_comparison.rename(index={"AP": "MAP"})

print("\nFinal Test Comparison:")
print(final_comparison)

# Save results
hybrid_metrics.to_csv(
    "data/evaluation/hybrid_test_metrics.csv", index=False
)

final_comparison.to_csv(
    "data/evaluation/hybrid_comparison.csv"
)

# Evaluation per subtopic
queries = pd.read_csv("data/evaluation/queries.csv")

def evaluate_by_subtopic(metrics, queries):
    merged = metrics.merge(
        queries[["query_id", "subtopic"]],
        on="query_id"
    )

    results = merged.groupby("subtopic").mean(numeric_only=True)
    results = results.rename(columns={"AP": "MAP"})

    return results


fusion_topics = evaluate_by_subtopic(fusion_metrics, queries)
nb_topics = evaluate_by_subtopic(test_metrics, queries)
hybrid_topics = evaluate_by_subtopic(hybrid_metrics, queries)

print("\nFusion per subtopic:")
print(fusion_topics)

print("\nNaive Bayes per subtopic:")
print(nb_topics)

print("\nHybrid per subtopic:")
print(hybrid_topics)

fusion_topics.to_csv("data/evaluation/fusion_topics.csv")
nb_topics.to_csv("data/evaluation/nb_topics.csv")
hybrid_topics.to_csv("data/evaluation/hybrid_topics.csv")