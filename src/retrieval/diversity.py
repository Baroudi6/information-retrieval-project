import numpy as np


def diverse_results(candidates, embeddings, k=10, relevance_weight=0.7):
    """Greedy MMR on normalized fusion scores and unit document vectors."""
    if not candidates or k <= 0:
        return []
    relevance = np.array([row["score"] for row in candidates], dtype=float)
    span = np.ptp(relevance)
    scaled = (relevance - relevance.min()) / span if span else np.ones_like(relevance)
    vectors = embeddings[[row["doc_index"] for row in candidates]]
    similarities = np.clip(vectors @ vectors.T, 0, 1)
    redundancy = np.zeros_like(scaled)
    available = np.ones(len(candidates), dtype=bool)
    selected = []
    for _ in range(min(k, len(candidates))):
        scores = relevance_weight * scaled - (1 - relevance_weight) * redundancy
        best = int(np.argmax(np.where(available, scores, -np.inf)))
        selected.append({**candidates[best], "score": float(scores[best]),
                         "fusion_rank": best + 1, "fusion_score": relevance[best],
                         "normalized_fusion": scaled[best], "redundancy": redundancy[best]})
        available[best] = False
        redundancy = np.maximum(redundancy, similarities[best])
    return selected