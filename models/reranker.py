"""
ML Re-Ranker for recommendation results.

Features:
- Keyword/genre matching boost (production-grade)
- User preference-based re-ranking
- Popularity-recency boost
- Genre diversity injection
- Artist/director matching
"""

import numpy as np
import math
import re
import time
from typing import Dict, List, Optional, Any
from collections import Counter


class ReRanker:
    """
    Re-ranks recommendation results using multiple signals:
    
    1. Base relevance score (from vector search similarity)
    2. User preference alignment (genre/language match)
    3. Popularity & recency boost
    4. Diversity penalty (avoid genre repetition)
    
    Final score = w1*relevance + w2*preference + w3*popularity + w4*recency - w5*penalty
    """
    
    # Tunable weights — balanced for production quality
    WEIGHT_KEYWORD = 0.30      # Genre/keyword match (high — fixes genre mismatch)
    WEIGHT_RELEVANCE = 0.22    # Vector similarity score
    WEIGHT_PREFERENCE = 0.10   # User preference alignment
    WEIGHT_POPULARITY = 0.13   # Popularity (boosted — famous movies rank higher)
    WEIGHT_RECENCY = 0.07      # Recency
    WEIGHT_RATING = 0.18       # Rating (boosted — highly-rated movies win)
    DIVERSITY_PENALTY = 0.10   # Genre repetition penalty
    
    # Known genres for matching
    GENRES = {
        'action', 'adventure', 'animation', 'comedy', 'crime', 'documentary',
        'drama', 'family', 'fantasy', 'history', 'horror', 'music', 'mystery',
        'romance', 'sci-fi', 'science fiction', 'thriller', 'war', 'western',
        'biographical', 'bollywood', 'anime', 'k-drama', 'superhero',
        'hip-hop', 'pop', 'rock', 'classical', 'jazz', 'r&b', 'country',
        'blues', 'reggae', 'indie', 'electronic', 'metal', 'folk', 'latin'
    }
    
    def __init__(self):
        self.genre_counts = Counter()  # Track genre frequency in results
    
    def rerank(
        self,
        results: List[Dict],
        user_profile = None,
        entities: Dict = None,
        diversity: bool = True
    ) -> List[Dict]:
        """
        Re-rank results using multiple signals.
        
        Args:
            results: Raw search results from ChromaDB
            user_profile: UserProfile with preference weights
            entities: Search entities (genre, mood, language)
            diversity: Whether to apply genre diversity
            
        Returns:
            Re-ranked list of results with updated scores
        """
        if not results or len(results) <= 1:
            return results
        
        entities = entities or {}
        self.genre_counts = Counter()
        
        # Score each result
        scored_results = []
        for result in results:
            final_score = self._compute_score(result, user_profile, entities)
            result['rerank_score'] = final_score
            scored_results.append(result)
        
        # Sort by final score (descending)
        scored_results.sort(key=lambda x: x.get('rerank_score', 0), reverse=True)
        
        # Apply diversity if enabled (greedy re-ordering)
        if diversity and len(scored_results) > 3:
            scored_results = self._apply_diversity(scored_results)
        
        return scored_results
    
    def _keyword_match_score(self, item: Dict, entities: Dict) -> float:
        """
        Compute keyword/genre match score.
        
        This is the MOST IMPORTANT signal — if a user asks for "thriller",
        results with Thriller genre must be strongly boosted. This is what
        Netflix/Hotstar do with hard genre matching.
        """
        score = 0.0
        query = str(entities.get('query', '')).lower()
        
        # --- Genre matching ---
        requested_genre = str(entities.get('genre', '')).lower().strip()
        item_genres = str(item.get('genres', item.get('genre', ''))).lower()
        
        # Extract genres from query if not explicitly set
        query_genres = set()
        if requested_genre:
            query_genres.add(requested_genre)
        for g in self.GENRES:
            if g in query:
                query_genres.add(g)
        
        # Match query genres against item genres
        if query_genres:
            matched = sum(1 for g in query_genres if g in item_genres)
            if matched > 0:
                score += min(1.0, matched * 0.5)  # Up to 1.0 for genre match
            else:
                score -= 0.3  # Penalize genre mismatch when user asked for specific genre
        
        # --- Artist/director matching ---
        artist = str(item.get('artist', '')).lower()
        director = str(item.get('director', '')).lower()
        
        # Check if query mentions any artist/director names
        if artist and len(artist) > 2:
            # Check for artist name fragments in query
            artist_parts = [p.strip() for p in artist.replace('|', ',').split(',') if len(p.strip()) > 2]
            for part in artist_parts[:3]:  # Check first 3 artists
                if part in query:
                    score += 0.6
                    break
        
        if director and len(director) > 2:
            director_parts = [p.strip() for p in director.replace('|', ',').split(',') if len(p.strip()) > 2]
            for part in director_parts[:2]:
                if part in query:
                    score += 0.6
                    break
        
        # --- Title matching ---
        title = str(item.get('title', '')).lower()
        # Check if query contains significant words from the title
        query_words = set(w for w in query.split() if len(w) > 3)
        title_words = set(w for w in title.split() if len(w) > 3)
        common = query_words & title_words
        if common:
            score += min(0.5, len(common) * 0.25)
        
        # --- Mood matching (for songs) ---
        query_mood = str(entities.get('mood', '')).lower()
        if query_mood:
            item_topic = str(item.get('topic', '')).lower()
            valence = 0
            try:
                valence = float(item.get('valence', 0))
            except (ValueError, TypeError):
                pass
            
            mood_map = {
                'happy': ('happy', 0.6), 'sad': ('sad', 0.3),
                'romantic': ('romantic', 0.5), 'relaxing': ('relaxing', 0.3),
                'angry': ('angry', 0.7), 'action': ('action', 0.6),
            }
            if query_mood in mood_map:
                expected_topic, expected_valence = mood_map[query_mood]
                if expected_topic in item_topic:
                    score += 0.4
                # Match on valence range
                if valence > 0:
                    if query_mood in ('happy', 'action', 'angry') and valence >= expected_valence:
                        score += 0.2
                    elif query_mood in ('sad', 'relaxing') and valence <= expected_valence:
                        score += 0.2
        
        return max(-0.3, min(1.0, score))  # Clamp to [-0.3, 1.0]
    
    def _compute_score(self, item: Dict, user_profile, entities: Dict) -> float:
        """Compute final re-ranking score for a single item."""
        
        # 1. Keyword/genre match (DOMINANT signal)
        keyword_score = self._keyword_match_score(item, entities)
        
        # 2. Base relevance (from vector search)
        relevance = float(item.get('score', item.get('similarity', 0.5)))
        
        # 3. User preference alignment
        pref_score = 0.0
        if user_profile:
            genres = str(item.get('genres', item.get('genre', '')))
            lang = str(item.get('language', item.get('original_language', '')))
            
            genre_s = user_profile.get_genre_score(genres)
            lang_s = user_profile.get_language_score(lang)
            pref_score = (genre_s * 0.7 + lang_s * 0.3)
        
        # 4. Popularity score (log-normalized)
        popularity = float(item.get('popularity', 0))
        pop_score = math.log1p(popularity) / 10.0
        pop_score = min(1.0, pop_score)
        
        # 5. Recency boost
        year = 0
        try:
            year = int(item.get('year', item.get('release_year', 0)))
        except (ValueError, TypeError):
            pass
        
        current_year = 2026
        if year > 0:
            years_old = max(0, current_year - year)
            recency_score = max(0.0, 1.0 - (years_old / 30.0))
        else:
            recency_score = 0.3
        
        # 6. Rating score
        rating = 0.0
        try:
            rating = float(item.get('rating', item.get('vote_average', 0)))
        except (ValueError, TypeError):
            pass
        rating_score = rating / 10.0
        
        # Combine — keyword match is the dominant signal
        final = (
            self.WEIGHT_KEYWORD * keyword_score +
            self.WEIGHT_RELEVANCE * relevance +
            self.WEIGHT_PREFERENCE * max(0, pref_score) +
            self.WEIGHT_POPULARITY * pop_score +
            self.WEIGHT_RECENCY * recency_score +
            self.WEIGHT_RATING * rating_score
        )
        
        return final
    
    def _apply_diversity(self, results: List[Dict]) -> List[Dict]:
        """
        Greedy diversity re-ordering.
        
        After picking each item, penalize subsequent items from the same genre.
        This ensures the user sees a variety of genres in the top results.
        """
        if len(results) <= 3:
            return results
        
        # Keep top result as-is
        reordered = [results[0]]
        remaining = results[1:]
        genre_seen = Counter()
        
        # Count genres from first result
        first_genres = str(results[0].get('genres', '')).lower().split('-')
        for g in first_genres:
            if g.strip():
                genre_seen[g.strip()] += 1
        
        while remaining:
            # Score each remaining item with diversity penalty
            best_idx = 0
            best_score = float('-inf')
            
            for i, item in enumerate(remaining):
                base_score = item.get('rerank_score', 0)
                
                # Calculate diversity penalty
                item_genres = str(item.get('genres', '')).lower().split('-')
                penalty = 0.0
                for g in item_genres:
                    g = g.strip()
                    if g and g in genre_seen:
                        penalty += self.DIVERSITY_PENALTY * genre_seen[g]
                
                adjusted_score = base_score - penalty
                
                if adjusted_score > best_score:
                    best_score = adjusted_score
                    best_idx = i
            
            # Pick the best item
            chosen = remaining.pop(best_idx)
            reordered.append(chosen)
            
            # Update genre counts
            chosen_genres = str(chosen.get('genres', '')).lower().split('-')
            for g in chosen_genres:
                if g.strip():
                    genre_seen[g.strip()] += 1
        
        return reordered
    
    # ================================================================
    # ANALYSIS METHODS
    # ================================================================
    
    def compute_diversity_score(self, results: List[Dict]) -> float:
        """
        Compute genre diversity score (0-1) for a set of results.
        Higher = more diverse.
        
        Uses Simpson's Diversity Index.
        """
        if not results:
            return 0.0
        
        genre_count = Counter()
        total = 0
        
        for item in results:
            genres = str(item.get('genres', item.get('genre', ''))).lower().split('-')
            for g in genres:
                g = g.strip()
                if g:
                    genre_count[g] += 1
                    total += 1
        
        if total <= 1:
            return 0.0
        
        # Simpson's Diversity Index: 1 - sum(n_i * (n_i - 1)) / (N * (N - 1))
        sum_n = sum(c * (c - 1) for c in genre_count.values())
        diversity = 1.0 - (sum_n / (total * (total - 1)))
        
        return diversity
    
    def compute_relevance_stats(self, results: List[Dict]) -> Dict[str, float]:
        """Compute statistics about result quality."""
        if not results:
            return {"avg_score": 0, "avg_rating": 0, "diversity": 0}
        
        scores = [float(r.get('score', r.get('rerank_score', 0))) for r in results]
        ratings = [float(r.get('rating', r.get('vote_average', 0))) for r in results if r.get('rating') or r.get('vote_average')]
        
        return {
            "avg_score": sum(scores) / len(scores) if scores else 0,
            "max_score": max(scores) if scores else 0,
            "avg_rating": sum(ratings) / len(ratings) if ratings else 0,
            "diversity": self.compute_diversity_score(results),
            "count": len(results)
        }


# Singleton
_reranker = None

def get_reranker() -> ReRanker:
    """Get or create global ReRanker instance."""
    global _reranker
    if _reranker is None:
        _reranker = ReRanker()
    return _reranker


if __name__ == "__main__":
    # Demo
    from models.user_profile import UserProfile
    
    # Create a user profile
    profile = UserProfile("demo_user")
    profile.update_from_search({"genre": "thriller", "language": "Hindi"})
    profile.update_from_search({"genre": "horror", "language": "Tamil"})
    profile.update_from_search({"genre": "thriller", "language": "Hindi"})
    
    # Mock search results
    results = [
        {"title": "Movie A", "score": 0.8, "genres": "Comedy-Romance", "rating": 7.5, "year": 2024, "popularity": 50, "language": "English"},
        {"title": "Movie B", "score": 0.75, "genres": "Thriller-Action", "rating": 8.0, "year": 2023, "popularity": 200, "language": "Hindi"},
        {"title": "Movie C", "score": 0.7, "genres": "Horror-Mystery", "rating": 8.2, "year": 2022, "popularity": 100, "language": "Tamil"},
        {"title": "Movie D", "score": 0.65, "genres": "Thriller-Crime", "rating": 7.8, "year": 2025, "popularity": 150, "language": "Hindi"},
        {"title": "Movie E", "score": 0.6, "genres": "Comedy-Drama", "rating": 6.5, "year": 2020, "popularity": 30, "language": "English"},
        {"title": "Movie F", "score": 0.55, "genres": "Horror-Thriller", "rating": 7.0, "year": 2024, "popularity": 80, "language": "Hindi"},
    ]
    
    reranker = ReRanker()
    
    print("=== BEFORE RE-RANKING ===")
    for r in results:
        print(f"  {r['title']}: score={r['score']}, genres={r['genres']}, lang={r['language']}")
    
    reranked = reranker.rerank(results, user_profile=profile, diversity=True)
    
    print("\n=== AFTER RE-RANKING ===")
    for r in reranked:
        print(f"  {r['title']}: rerank={r['rerank_score']:.3f}, genres={r['genres']}, lang={r['language']}")
    
    print(f"\nDiversity score: {reranker.compute_diversity_score(reranked):.3f}")
    print(f"Stats: {reranker.compute_relevance_stats(reranked)}")
