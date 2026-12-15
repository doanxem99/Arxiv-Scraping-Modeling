from collections.abc import Mapping, Sequence

import numpy as np


def split_paper_ids(
    paper_ids: Sequence[str],
    seed: int = 42,
    train_frac: float = 0.7,
    valid_frac: float = 0.15,
) -> dict[str, list[str]]:
    ids = sorted(set(paper_ids))
    if len(ids) < 5:
        raise ValueError("at least 5 papers are required to build train/valid/test splits")

    rng = np.random.default_rng(seed)
    shuffled = list(ids)
    rng.shuffle(shuffled)
    n_valid = max(1, int(len(shuffled) * valid_frac))
    n_test = max(1, int(len(shuffled) * valid_frac))
    n_train = len(shuffled) - n_valid - n_test
    if n_train < 1:
        raise ValueError("at least 5 papers are required to build train/valid/test splits")
    return {
        "train": sorted(shuffled[:n_train]),
        "valid": sorted(shuffled[n_train : n_train + n_valid]),
        "test": sorted(shuffled[n_train + n_valid :]),
    }


def bootstrap_ci(
    values: Sequence[float], n_resamples: int = 1000, seed: int = 42
) -> list[float]:
    if not values:
        raise ValueError("Cannot bootstrap an empty sequence")
    array = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(array), size=(n_resamples, len(array)))
    means = array[indices].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return [float(low), float(high)]


def evaluate_rankings(
    rankings: Mapping[str, Mapping[str, Sequence[str]]],
    ground_truth: Mapping[str, Mapping[str, str]],
    k: int = 5,
) -> dict:
    reciprocal_ranks: list[float] = []
    hits_at_1 = 0
    hits_at_k = 0
    for paper_id, queries in ground_truth.items():
        paper_rankings = rankings.get(paper_id, {})
        for bibtex_key, true_id in queries.items():
            ranked = list(paper_rankings.get(bibtex_key, []))
            try:
                rank = ranked.index(true_id) + 1
            except ValueError:
                rank = None
            if rank is not None and rank <= k:
                reciprocal_ranks.append(1.0 / rank)
                hits_at_k += 1
            else:
                reciprocal_ranks.append(0.0)
            if rank == 1:
                hits_at_1 += 1

    n_queries = len(reciprocal_ranks)
    if n_queries == 0:
        raise ValueError("No ground-truth queries to evaluate")
    return {
        "k": k,
        "n_queries": n_queries,
        "mrr_at_k": float(np.mean(reciprocal_ranks)),
        "mrr_at_k_ci": bootstrap_ci(reciprocal_ranks),
        "recall_at_1": hits_at_1 / n_queries,
        "recall_at_k": hits_at_k / n_queries,
    }
