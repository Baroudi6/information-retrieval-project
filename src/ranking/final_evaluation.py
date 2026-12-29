from sklearn.model_selection import train_test_split
import pandas as pd
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from scipy.stats import permutation_test
from src.evaluation.metrics import (
    precision_at_k, recall_at_k, avg_precision, ndcg_at_k
)
import joblib
import os

df = pd.read_csv("data/evaluation/features.csv")
queries = pd.read_csv("data/evaluation/queries.csv")

train_ids, test_ids = train_test_split(
    queries["query_id"],
    test_size=0.3,
    random_state=42,
    stratify=queries["subtopic"]
)

train_df = df[df["query_id"].isin(train_ids)]
test_df = df[df["query_id"].isin(test_ids)]

print("Training queries:", train_ids.tolist())
print("Testing queries:", test_ids.tolist())

print("Training:", train_df.shape)
print("Testing:", test_df.shape)


##########################################################################################33

excluded = ["query_id", "doc_id", "relevance", "fusion_score"]

X_train = train_df.drop(columns=excluded)
y_train = train_df["relevance"]

X_test = test_df.drop(columns=excluded)
y_test = test_df["relevance"]

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

nb_model = GaussianNB()
nb_model.fit(X_train_scaled, y_train)

nb_scores = nb_model.predict_proba(X_test_scaled)[:, 1]

###################################################################################################33

results = test_df[
    ["query_id", "doc_id", "relevance", "fusion_score"]
].copy()

results["nb_score"] = nb_scores

results["fusion_rank"] = results.groupby(
    "query_id"
)["fusion_score"].rank(pct=True)

results["nb_rank"] = results.groupby(
    "query_id"
)["nb_score"].rank(pct=True)

results["hybrid_score"] = (
    0.5 * results["fusion_rank"]
    + 0.5 * results["nb_rank"]
)

########################################################################################3

def evaluate_model(results, score_column):
    metrics = []

    for query_id, group in results.groupby("query_id"):
        ranked = group.sort_values(
            by=[score_column, "doc_id"],
            ascending=[False, True]
        )

        relevance = ranked["relevance"].tolist()

        metrics.append({
            "query_id": query_id,
            "precision@10": precision_at_k(relevance, 10),
            "recall@10": recall_at_k(relevance, 10),
            "AP": avg_precision(relevance),
            "nDCG@10": ndcg_at_k(relevance, 10)
        })

    return pd.DataFrame(metrics)


fusion_metrics = evaluate_model(results, "fusion_score")
nb_metrics = evaluate_model(results, "nb_score")
hybrid_metrics = evaluate_model(results, "hybrid_score")

comparison = pd.DataFrame({
    "Phase 1 Fusion": fusion_metrics.mean(numeric_only=True),
    "Phase 2 NB": nb_metrics.mean(numeric_only=True),
    "Hybrid": hybrid_metrics.mean(numeric_only=True)
})

comparison = comparison.rename(index={"AP": "MAP"})

print("\nFinal Comparison:")
print(comparison)

###################################################################################

def evaluate_by_subtopic(metrics):
    merged = metrics.merge(
        queries[["query_id", "subtopic"]],
        on="query_id"
    )

    topics = merged.groupby("subtopic").mean(numeric_only=True)

    return topics.rename(columns={"AP": "MAP"})


fusion_topics = evaluate_by_subtopic(fusion_metrics)
nb_topics = evaluate_by_subtopic(nb_metrics)
hybrid_topics = evaluate_by_subtopic(hybrid_metrics)

print("\nFusion per subtopic:")
print(fusion_topics)

print("\nNaive Bayes per subtopic:")
print(nb_topics)

print("\nHybrid per subtopic:")
print(hybrid_topics)

#################################################################################

def mean_difference(a, b):
    return round(a.mean() - b.mean() ,12)


fusion = fusion_metrics.set_index("query_id")
nb = nb_metrics.set_index("query_id")

metrics_list = ["precision@10", "recall@10", "AP", "nDCG@10"]

p_values = {}

for metric in metrics_list:
    phase1 = fusion.loc[test_ids, metric].to_numpy()
    phase2 = nb.loc[test_ids, metric].to_numpy()

    result = permutation_test(
        (phase1, phase2),
        mean_difference,
        permutation_type="samples",
        alternative="two-sided",
        n_resamples=float("inf"),
        vectorized=False
    )

    p_values[metric] = result.pvalue

    print(f"{metric}: p-value = {result.pvalue:.4f}")

    ###################################################################################

    cases = pd.DataFrame({
    "Fusion": fusion["nDCG@10"],
    "Naive Bayes": nb["nDCG@10"]
})

cases["Difference"] = cases["Naive Bayes"] - cases["Fusion"]

cases = cases.sort_values("Difference", ascending=False)

print("\nHelped and Hurt Cases:")
print(cases)

#####################################################################################

comparison.to_csv("data/evaluation/comparison_70_30.csv")

fusion_topics.to_csv("data/evaluation/fusion_topics_70_30.csv")
nb_topics.to_csv("data/evaluation/nb_topics_70_30.csv")
hybrid_topics.to_csv("data/evaluation/hybrid_topics_70_30.csv")

cases.to_csv("data/evaluation/cases_70_30.csv")

pd.Series(p_values, name="p_value").to_csv(
    "data/evaluation/significance_70_30.csv"
)

results.to_csv(
    "data/evaluation/predictions_70_30.csv", index=False
)

# Save trained model and scaler
os.makedirs("models", exist_ok=True)

joblib.dump(nb_model, "models/naive_bayes.pkl")
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(X_train.columns.tolist(), "models/features.pkl")

print("Model saved successfully.")