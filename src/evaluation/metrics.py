import math as m
def precision_at_k(relevance, k=10):
    top_k = relevance[:k]
    return sum(top_k) / k if k > 0 else 0

def recall_at_k(relevance, k=10):
    top_k = relevance[:k]
    return sum(top_k) / sum(relevance) if sum(relevance) > 0 else 0

def avg_precision(relevance):
    precisions = []

    for i in range(1, len(relevance) + 1):
        if relevance[i - 1] == 1: #i -1 coz ranking starts at 1 while python indexing starts at 0
            precisions.append(precision_at_k(relevance, i))

    total_relevant = sum(relevance)
    return sum(precisions) / total_relevant if total_relevant else 0


def dcg_at_k(relevance, k=10):
    dcg = 0
    for i, rel in enumerate(relevance[:k], start=1):
        dcg += (2 ** rel - 1) / m.log2(i + 1)  #i + 1 because log2(1) =0 which lead to division by zero
    return dcg

def ndcg_at_k(relevance, k=10):
    dcg = dcg_at_k(relevance, k)
    ideal_relevance = sorted(relevance, reverse=True)
    idcg = dcg_at_k(ideal_relevance, k)
    return dcg / idcg if idcg > 0 else 0

