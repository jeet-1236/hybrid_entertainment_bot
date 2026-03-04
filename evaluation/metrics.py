"""
Recommendation Quality Metrics.

Implements standard IR/RecSys evaluation metrics:
- Precision@K, Recall@K
- NDCG (Normalized Discounted Cumulative Gain)
- MRR (Mean Reciprocal Rank)
- Diversity (Simpson's Index)
- Coverage
- Latency tracking
"""

import math
import time
import numpy as np
from typing import Dict, List, Optional, Set, Any
from collections import Counter
from functools import wraps


class RecommendationMetrics:
    """Compute recommendation quality metrics."""
    
    @staticmethod
    def precision_at_k(predicted: List[str], relevant: Set[str], k: int = 5) -> float:
        """
        Precision@K: fraction of top-K predictions that are relevant.
        
        Args:
            predicted: Ordered list of predicted item IDs/titles
            relevant: Set of relevant item IDs/titles
            k: Number of top items to consider
        """
        if not predicted or not relevant or k <= 0:
            return 0.0
        
        top_k = predicted[:k]
        hits = sum(1 for item in top_k if item in relevant)
        return hits / k
    
    @staticmethod
    def recall_at_k(predicted: List[str], relevant: Set[str], k: int = 5) -> float:
        """
        Recall@K: fraction of relevant items that appear in top-K predictions.
        """
        if not predicted or not relevant or k <= 0:
            return 0.0
        
        top_k = predicted[:k]
        hits = sum(1 for item in top_k if item in relevant)
        return hits / len(relevant)
    
    @staticmethod
    def ndcg_at_k(predicted: List[str], relevant: Set[str], k: int = 5) -> float:
        """
        NDCG@K: Normalized Discounted Cumulative Gain.
        
        Rewards relevant items appearing higher in the ranked list.
        """
        if not predicted or not relevant or k <= 0:
            return 0.0
        
        # DCG
        dcg = 0.0
        for i, item in enumerate(predicted[:k]):
            if item in relevant:
                dcg += 1.0 / math.log2(i + 2)  # i+2 because log2(1) = 0
        
        # Ideal DCG (all relevant items at top)
        ideal_count = min(len(relevant), k)
        idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_count))
        
        if idcg == 0:
            return 0.0
        
        return dcg / idcg
    
    @staticmethod
    def mrr(predicted_lists: List[List[str]], relevant_sets: List[Set[str]]) -> float:
        """
        Mean Reciprocal Rank across multiple queries.
        
        For each query, the reciprocal rank is 1/position of the first relevant item.
        """
        if not predicted_lists:
            return 0.0
        
        rr_sum = 0.0
        for predicted, relevant in zip(predicted_lists, relevant_sets):
            for i, item in enumerate(predicted):
                if item in relevant:
                    rr_sum += 1.0 / (i + 1)
                    break
        
        return rr_sum / len(predicted_lists)
    
    @staticmethod
    def diversity_score(results: List[Dict], genre_key: str = 'genres') -> float:
        """
        Genre diversity using Simpson's Diversity Index.
        
        Range: 0 (all same genre) to 1 (perfectly diverse).
        """
        if not results:
            return 0.0
        
        genre_count = Counter()
        total = 0
        
        for item in results:
            genres = str(item.get(genre_key, '')).lower().replace(',', '-').split('-')
            for g in genres:
                g = g.strip()
                if g:
                    genre_count[g] += 1
                    total += 1
        
        if total <= 1:
            return 0.0
        
        sum_n = sum(c * (c - 1) for c in genre_count.values())
        return 1.0 - (sum_n / (total * (total - 1)))
    
    @staticmethod
    def coverage(recommended_items: Set[str], catalog_size: int) -> float:
        """
        Catalog coverage: fraction of total catalog that gets recommended.
        """
        if catalog_size <= 0:
            return 0.0
        return len(recommended_items) / catalog_size
    
    @staticmethod
    def novelty(results: List[Dict], popularity_key: str = 'popularity') -> float:
        """
        Novelty: average self-information of recommendations.
        
        Higher = less popular items (more novel recommendations).
        """
        if not results:
            return 0.0
        
        novelties = []
        for item in results:
            pop = float(item.get(popularity_key, 1))
            if pop > 0:
                novelties.append(-math.log2(pop / 1000.0 + 0.001))
        
        return sum(novelties) / len(novelties) if novelties else 0.0


class LatencyTracker:
    """Track and aggregate latency measurements."""
    
    def __init__(self):
        self.measurements: Dict[str, List[float]] = {}
    
    def measure(self, label: str):
        """Decorator/context manager to measure function latency."""
        class _Timer:
            def __init__(self, tracker, lbl):
                self.tracker = tracker
                self.label = lbl
                self.start = None
            
            def __enter__(self):
                self.start = time.time()
                return self
            
            def __exit__(self, *args):
                elapsed = (time.time() - self.start) * 1000  # ms
                if self.label not in self.tracker.measurements:
                    self.tracker.measurements[self.label] = []
                self.tracker.measurements[self.label].append(elapsed)
        
        return _Timer(self, label)
    
    def get_stats(self, label: str = None) -> Dict[str, Any]:
        """Get latency statistics."""
        if label and label in self.measurements:
            vals = self.measurements[label]
            return {
                "label": label,
                "count": len(vals),
                "mean_ms": sum(vals) / len(vals),
                "min_ms": min(vals),
                "max_ms": max(vals),
                "p50_ms": sorted(vals)[len(vals) // 2],
                "p95_ms": sorted(vals)[int(len(vals) * 0.95)] if len(vals) > 1 else vals[0]
            }
        
        # All stats
        all_stats = {}
        for lbl in self.measurements:
            all_stats[lbl] = self.get_stats(lbl)
        return all_stats
    
    def reset(self):
        """Reset all measurements."""
        self.measurements = {}


# Global tracker
_latency_tracker = LatencyTracker()

def get_latency_tracker() -> LatencyTracker:
    return _latency_tracker


if __name__ == "__main__":
    # Demo
    metrics = RecommendationMetrics()
    
    # Simulated results
    predicted = ["Tumbbad", "Stree", "Drishyam", "3 Idiots", "KGF"]
    relevant = {"Tumbbad", "Stree", "KGF", "Dangal"}
    
    print("=== Metrics Demo ===")
    print(f"Precision@3: {metrics.precision_at_k(predicted, relevant, 3):.3f}")
    print(f"Precision@5: {metrics.precision_at_k(predicted, relevant, 5):.3f}")
    print(f"Recall@3:    {metrics.recall_at_k(predicted, relevant, 3):.3f}")
    print(f"Recall@5:    {metrics.recall_at_k(predicted, relevant, 5):.3f}")
    print(f"NDCG@5:      {metrics.ndcg_at_k(predicted, relevant, 5):.3f}")
    
    # MRR
    preds = [
        ["Movie A", "Tumbbad", "Movie C"],
        ["Stree", "Movie B", "Movie C"],
        ["Movie A", "Movie B", "KGF"]
    ]
    rels = [{"Tumbbad"}, {"Stree", "Dangal"}, {"KGF"}]
    print(f"MRR:         {metrics.mrr(preds, rels):.3f}")
    
    # Diversity
    items = [
        {"genres": "Horror-Fantasy"},
        {"genres": "Action-Thriller"},
        {"genres": "Comedy-Romance"},
        {"genres": "Horror-Mystery"},
        {"genres": "Drama-Biography"},
    ]
    print(f"Diversity:   {metrics.diversity_score(items):.3f}")
    
    # Coverage
    recommended = {"Tumbbad", "Stree", "KGF", "Drishyam", "3 Idiots", "Dangal", "Bahubali"}
    print(f"Coverage:    {metrics.coverage(recommended, 5000):.4f}")
    
    # Latency
    tracker = LatencyTracker()
    with tracker.measure("search"):
        time.sleep(0.05)
    with tracker.measure("search"):
        time.sleep(0.03)
    with tracker.measure("rerank"):
        time.sleep(0.01)
    print(f"\nLatency stats: {tracker.get_stats()}")
