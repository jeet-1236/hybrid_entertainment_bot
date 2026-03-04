"""
Evaluation Pipeline for Recommendation System.

Runs benchmark test cases against the chatbot and measures:
- Intent detection accuracy
- Recommendation quality (Precision@K, NDCG, Diversity)
- Latency (search, re-rank, total)
- Coverage statistics

Usage:
    python evaluation/evaluate_pipeline.py                # Full evaluation
    python evaluation/evaluate_pipeline.py --quick        # Quick (10 cases)
    python evaluation/evaluate_pipeline.py --intent-only  # Just intent accuracy
"""

import sys
import os
import json
import time
import argparse
from typing import Dict, List, Any
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.metrics import RecommendationMetrics, LatencyTracker


def load_test_cases(filepath: str = None) -> List[Dict]:
    """Load test cases from JSON file."""
    if filepath is None:
        filepath = os.path.join(os.path.dirname(__file__), "test_cases.json")
    
    with open(filepath, 'r') as f:
        data = json.load(f)
    
    return data.get("test_cases", [])


def init_conversation_manager():
    """Initialize the conversation manager."""
    try:
        from chatbot.conversation_manager import ConversationManager
        manager = ConversationManager()
        return manager
    except Exception as e:
        print(f"❌ Failed to initialize ConversationManager: {e}")
        return None


def evaluate_intent_accuracy(manager, test_cases: List[Dict], tracker: LatencyTracker) -> Dict:
    """Evaluate intent detection accuracy."""
    print("\n" + "=" * 60)
    print("📊 INTENT DETECTION EVALUATION")
    print("=" * 60)
    
    total = 0
    correct = 0
    intent_stats = defaultdict(lambda: {"total": 0, "correct": 0})
    errors = []
    
    for tc in test_cases:
        query = tc["query"]
        expected_intent = tc["expected_intent"]
        
        with tracker.measure("intent_detection"):
            result = manager.process_message(query, session_id="eval_intent")
        
        predicted_intent = result.get("intent", "unknown")
        
        total += 1
        intent_stats[expected_intent]["total"] += 1
        
        if predicted_intent == expected_intent:
            correct += 1
            intent_stats[expected_intent]["correct"] += 1
        else:
            errors.append({
                "id": tc.get("id"),
                "query": query,
                "expected": expected_intent,
                "predicted": predicted_intent
            })
    
    accuracy = correct / total if total > 0 else 0
    
    print(f"\n  Overall Accuracy: {accuracy:.1%} ({correct}/{total})")
    print(f"\n  Per-Intent Breakdown:")
    for intent, stats in sorted(intent_stats.items()):
        acc = stats["correct"] / stats["total"] if stats["total"] > 0 else 0
        print(f"    {intent:15s}: {acc:.1%} ({stats['correct']}/{stats['total']})")
    
    if errors:
        print(f"\n  ❌ Misclassified ({len(errors)}):")
        for e in errors[:10]:  # Show first 10
            print(f"    [{e['id']}] \"{e['query']}\" → expected:{e['expected']}, got:{e['predicted']}")
    
    return {
        "accuracy": accuracy,
        "total": total,
        "correct": correct,
        "per_intent": dict(intent_stats),
        "errors": errors
    }


def evaluate_search_quality(manager, test_cases: List[Dict], tracker: LatencyTracker, metrics: RecommendationMetrics) -> Dict:
    """Evaluate search result quality."""
    print("\n" + "=" * 60)
    print("🔍 SEARCH QUALITY EVALUATION")
    print("=" * 60)
    
    search_cases = [tc for tc in test_cases if tc.get("expected_intent") in ("search", "mood")]
    
    precision_scores = []
    ndcg_scores = []
    diversity_scores = []
    has_results_count = 0
    min_results_pass = 0
    all_recommended = set()
    
    for tc in search_cases:
        query = tc["query"]
        relevant = set(tc.get("relevant_titles", []))
        min_results = tc.get("min_results", 1)
        
        with tracker.measure("full_search"):
            result = manager.process_message(query, session_id="eval_search")
        
        results = result.get("results", [])
        
        if results:
            has_results_count += 1
        
        if len(results) >= min_results:
            min_results_pass += 1
        
        # Extract titles
        predicted_titles = [str(r.get("title", r.get("track_name", ""))) for r in results]
        all_recommended.update(predicted_titles)
        
        # Compute metrics (only if we have relevant titles to compare against)
        if relevant:
            p = metrics.precision_at_k(predicted_titles, relevant, k=5)
            n = metrics.ndcg_at_k(predicted_titles, relevant, k=5)
            precision_scores.append(p)
            ndcg_scores.append(n)
        
        # Diversity
        d = metrics.diversity_score(results)
        diversity_scores.append(d)
    
    avg_precision = sum(precision_scores) / len(precision_scores) if precision_scores else 0
    avg_ndcg = sum(ndcg_scores) / len(ndcg_scores) if ndcg_scores else 0
    avg_diversity = sum(diversity_scores) / len(diversity_scores) if diversity_scores else 0
    result_rate = has_results_count / len(search_cases) if search_cases else 0
    min_rate = min_results_pass / len(search_cases) if search_cases else 0
    
    print(f"\n  Test cases evaluated: {len(search_cases)}")
    print(f"  Result return rate:  {result_rate:.1%}")
    print(f"  Min results pass:    {min_rate:.1%}")
    print(f"  Avg Precision@5:     {avg_precision:.3f}")
    print(f"  Avg NDCG@5:          {avg_ndcg:.3f}")
    print(f"  Avg Diversity:       {avg_diversity:.3f}")
    print(f"  Unique items seen:   {len(all_recommended)}")
    
    return {
        "test_count": len(search_cases),
        "result_rate": result_rate,
        "min_results_pass_rate": min_rate,
        "avg_precision_at_5": avg_precision,
        "avg_ndcg_at_5": avg_ndcg,
        "avg_diversity": avg_diversity,
        "unique_items": len(all_recommended)
    }


def evaluate_latency(tracker: LatencyTracker) -> Dict:
    """Print and return latency statistics."""
    print("\n" + "=" * 60)
    print("⏱️  LATENCY STATISTICS")
    print("=" * 60)
    
    all_stats = tracker.get_stats()
    
    for label, stats in all_stats.items():
        print(f"\n  {label}:")
        print(f"    Count:  {stats['count']}")
        print(f"    Mean:   {stats['mean_ms']:.1f} ms")
        print(f"    Min:    {stats['min_ms']:.1f} ms")
        print(f"    Max:    {stats['max_ms']:.1f} ms")
        print(f"    P50:    {stats['p50_ms']:.1f} ms")
        print(f"    P95:    {stats['p95_ms']:.1f} ms")
    
    return all_stats


def run_evaluation(quick: bool = False, intent_only: bool = False):
    """Run the full evaluation pipeline."""
    print("=" * 60)
    print("🎯 RECOMMENDATION SYSTEM EVALUATION")
    print("=" * 60)
    
    # Load test cases
    test_cases = load_test_cases()
    if quick:
        test_cases = test_cases[:10]
    
    print(f"\n  Loaded {len(test_cases)} test cases")
    
    # Initialize
    manager = init_conversation_manager()
    if manager is None:
        print("❌ Cannot run evaluation without ConversationManager")
        return
    
    metrics = RecommendationMetrics()
    tracker = LatencyTracker()
    
    start_time = time.time()
    
    # Run evaluations
    intent_results = evaluate_intent_accuracy(manager, test_cases, tracker)
    
    search_results = {}
    if not intent_only:
        search_results = evaluate_search_quality(manager, test_cases, tracker, metrics)
    
    latency_results = evaluate_latency(tracker)
    
    total_time = time.time() - start_time
    
    # Summary
    print("\n" + "=" * 60)
    print("📋 EVALUATION SUMMARY")
    print("=" * 60)
    
    print(f"\n  Total evaluation time: {total_time:.1f}s")
    print(f"  Intent accuracy:      {intent_results['accuracy']:.1%}")
    if search_results:
        print(f"  Result return rate:   {search_results['result_rate']:.1%}")
        print(f"  Avg Precision@5:      {search_results['avg_precision_at_5']:.3f}")
        print(f"  Avg NDCG@5:           {search_results['avg_ndcg_at_5']:.3f}")
        print(f"  Avg Diversity:        {search_results['avg_diversity']:.3f}")
    
    # Save results
    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "test_cases_count": len(test_cases),
        "total_time_seconds": total_time,
        "intent": intent_results,
        "search": search_results,
        "latency": {k: v for k, v in latency_results.items()} if isinstance(latency_results, dict) else {}
    }
    
    results_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "eval_results")
    os.makedirs(results_dir, exist_ok=True)
    results_file = os.path.join(results_dir, f"eval_{time.strftime('%Y%m%d_%H%M%S')}.json")
    
    with open(results_file, 'w') as f:
        json.dump(report, f, indent=2, default=str)
    
    print(f"\n  📄 Results saved to: {results_file}")
    
    # Grade
    grade = "A" if intent_results['accuracy'] >= 0.85 else \
            "B" if intent_results['accuracy'] >= 0.70 else \
            "C" if intent_results['accuracy'] >= 0.55 else "D"
    
    print(f"\n  🏆 Overall Grade: {grade}")
    print("=" * 60)
    
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate recommendation system")
    parser.add_argument("--quick", action="store_true", help="Run quick eval (10 cases)")
    parser.add_argument("--intent-only", action="store_true", help="Only evaluate intent accuracy")
    
    args = parser.parse_args()
    run_evaluation(quick=args.quick, intent_only=args.intent_only)
