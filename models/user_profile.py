"""
User Profile System for personalized recommendations.

Features:
- Tracks user preferences: genres, languages, moods, liked/disliked items
- Learns preference weights from conversation feedback
- Provides preference vectors for re-ranking
- Session persistence via JSON serialization
"""

import json
import os
import time
import math
from typing import Dict, List, Optional, Any
from collections import defaultdict


class UserProfile:
    """
    Tracks and learns user preferences for personalized recommendations.
    
    Preference weights are updated with exponential decay — recent interactions
    have more influence than older ones.
    """
    
    DECAY_FACTOR = 0.95  # How fast old preferences decay
    
    def __init__(self, user_id: str = "default"):
        self.user_id = user_id
        self.created_at = time.time()
        self.last_updated = time.time()
        self.interaction_count = 0
        
        # Weighted preference scores (genre -> weight)
        self.genre_weights: Dict[str, float] = defaultdict(float)
        self.language_weights: Dict[str, float] = defaultdict(float)
        self.mood_weights: Dict[str, float] = defaultdict(float)
        
        # Explicit feedback
        self.liked_items: List[Dict] = []      # Items user explicitly liked
        self.disliked_items: List[Dict] = []   # Items user explicitly disliked
        
        # Interaction history
        self.search_history: List[str] = []    # Recent queries
        self.viewed_items: List[str] = []      # Item IDs user viewed details of
        
        # Computed preference vector
        self._preference_keywords: List[str] = []
    
    # ================================================================
    # PREFERENCE LEARNING
    # ================================================================
    
    def update_from_search(self, entities: Dict):
        """
        Update preferences from a search query.
        
        Implicit signal: user chose to search for this, so they're interested.
        """
        self.interaction_count += 1
        self.last_updated = time.time()
        
        # Apply decay to existing weights
        self._apply_decay()
        
        # Genre
        genre = entities.get('genre', '')
        if genre:
            self.genre_weights[genre.lower()] += 1.0
        
        # Language
        language = entities.get('language', '')
        if language:
            self.language_weights[language.lower()] += 1.0
        
        # Mood
        mood = entities.get('mood', '')
        if mood:
            self.mood_weights[mood.lower()] += 1.0
        
        # Search history
        query = entities.get('query', '')
        if query:
            self.search_history.append(query)
            self.search_history = self.search_history[-30:]  # Keep last 30
        
        # Rebuild preference keywords
        self._rebuild_preference_keywords()
    
    def update_from_results(self, results: List[Dict], clicked_indices: List[int] = None):
        """
        Update preferences from search results the user interacted with.
        
        clicked_indices: indices of results the user clicked on / asked about
        """
        if not clicked_indices:
            return
        
        for idx in clicked_indices:
            if 0 <= idx < len(results):
                item = results[idx]
                genres = str(item.get('genres', item.get('genre', '')))
                for g in genres.split('-'):
                    g = g.strip().lower()
                    if g:
                        self.genre_weights[g] += 0.5  # Implicit click signal
                
                lang = item.get('language', item.get('original_language', ''))
                if lang:
                    self.language_weights[str(lang).lower()] += 0.3
    
    def record_like(self, item: Dict):
        """Record explicit positive feedback."""
        self.liked_items.append({
            'id': item.get('id'),
            'title': item.get('title', ''),
            'genres': item.get('genres', ''),
            'language': item.get('language', ''),
            'timestamp': time.time()
        })
        self.liked_items = self.liked_items[-50:]  # Keep last 50
        
        # Strong genre signal from explicit like
        genres = str(item.get('genres', ''))
        for g in genres.split('-'):
            g = g.strip().lower()
            if g:
                self.genre_weights[g] += 2.0
    
    def record_dislike(self, item: Dict):
        """Record explicit negative feedback."""
        self.disliked_items.append({
            'id': item.get('id'),
            'title': item.get('title', ''),
            'genres': item.get('genres', ''),
            'timestamp': time.time()
        })
        self.disliked_items = self.disliked_items[-50:]
        
        # Negative genre signal
        genres = str(item.get('genres', ''))
        for g in genres.split('-'):
            g = g.strip().lower()
            if g:
                self.genre_weights[g] -= 1.0
    
    def _apply_decay(self):
        """Apply exponential decay to all weights so recent interactions matter more."""
        for key in self.genre_weights:
            self.genre_weights[key] *= self.DECAY_FACTOR
        for key in self.language_weights:
            self.language_weights[key] *= self.DECAY_FACTOR
        for key in self.mood_weights:
            self.mood_weights[key] *= self.DECAY_FACTOR
    
    def _rebuild_preference_keywords(self):
        """Build a list of preference keywords for embedding-based matching."""
        keywords = []
        
        # Top genres
        top_genres = sorted(self.genre_weights.items(), key=lambda x: x[1], reverse=True)[:5]
        keywords.extend([g for g, w in top_genres if w > 0.5])
        
        # Top languages
        top_langs = sorted(self.language_weights.items(), key=lambda x: x[1], reverse=True)[:3]
        keywords.extend([l for l, w in top_langs if w > 0.3])
        
        # Top moods
        top_moods = sorted(self.mood_weights.items(), key=lambda x: x[1], reverse=True)[:2]
        keywords.extend([m for m, w in top_moods if w > 0.3])
        
        self._preference_keywords = keywords
    
    # ================================================================
    # PREFERENCE SCORES
    # ================================================================
    
    def get_genre_score(self, genres: str) -> float:
        """Score how well genres match user preferences (-1 to 1)."""
        if not genres:
            return 0.0
        
        score = 0.0
        count = 0
        for g in str(genres).split('-'):
            g = g.strip().lower()
            if g in self.genre_weights:
                score += self.genre_weights[g]
                count += 1
        
        if count == 0:
            return 0.0
        
        # Normalize to -1..1 range
        raw = score / count
        return max(-1.0, min(1.0, raw / 3.0))
    
    def get_language_score(self, language: str) -> float:
        """Score how well language matches user preferences (0 to 1)."""
        if not language:
            return 0.0
        
        lang_lower = str(language).lower()
        weight = self.language_weights.get(lang_lower, 0.0)
        return max(0.0, min(1.0, weight / 3.0))
    
    def get_preference_keywords(self) -> List[str]:
        """Get keyword list representing user's current preferences."""
        return self._preference_keywords.copy()
    
    def get_top_genres(self, n: int = 5) -> List[str]:
        """Get top N preferred genres."""
        sorted_genres = sorted(self.genre_weights.items(), key=lambda x: x[1], reverse=True)
        return [g for g, w in sorted_genres[:n] if w > 0]
    
    def get_top_languages(self, n: int = 3) -> List[str]:
        """Get top N preferred languages."""
        sorted_langs = sorted(self.language_weights.items(), key=lambda x: x[1], reverse=True)
        return [l for l, w in sorted_langs[:n] if w > 0]
    
    def get_summary(self) -> str:
        """Get a human-readable summary of preferences."""
        parts = []
        
        top_genres = self.get_top_genres(3)
        if top_genres:
            parts.append(f"Favorite genres: {', '.join(top_genres)}")
        
        top_langs = self.get_top_languages(2)
        if top_langs:
            parts.append(f"Languages: {', '.join(top_langs)}")
        
        top_moods = sorted(self.mood_weights.items(), key=lambda x: x[1], reverse=True)[:2]
        if top_moods and top_moods[0][1] > 0:
            parts.append(f"Moods: {', '.join(m for m, _ in top_moods)}")
        
        if self.liked_items:
            parts.append(f"Liked: {len(self.liked_items)} items")
        
        return " | ".join(parts) if parts else "New user — no preferences yet"
    
    # ================================================================
    # PERSISTENCE
    # ================================================================
    
    def save(self, directory: str = "data/profiles"):
        """Save profile to disk."""
        os.makedirs(directory, exist_ok=True)
        filepath = os.path.join(directory, f"{self.user_id}.json")
        
        data = {
            "user_id": self.user_id,
            "created_at": self.created_at,
            "last_updated": self.last_updated,
            "interaction_count": self.interaction_count,
            "genre_weights": dict(self.genre_weights),
            "language_weights": dict(self.language_weights),
            "mood_weights": dict(self.mood_weights),
            "liked_items": self.liked_items,
            "disliked_items": self.disliked_items,
            "search_history": self.search_history,
            "viewed_items": self.viewed_items
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
    
    @classmethod
    def load(cls, user_id: str, directory: str = "data/profiles") -> 'UserProfile':
        """Load profile from disk, or create new if not found."""
        filepath = os.path.join(directory, f"{user_id}.json")
        
        if os.path.exists(filepath):
            with open(filepath, 'r') as f:
                data = json.load(f)
            
            profile = cls(user_id)
            profile.created_at = data.get("created_at", time.time())
            profile.last_updated = data.get("last_updated", time.time())
            profile.interaction_count = data.get("interaction_count", 0)
            profile.genre_weights = defaultdict(float, data.get("genre_weights", {}))
            profile.language_weights = defaultdict(float, data.get("language_weights", {}))
            profile.mood_weights = defaultdict(float, data.get("mood_weights", {}))
            profile.liked_items = data.get("liked_items", [])
            profile.disliked_items = data.get("disliked_items", [])
            profile.search_history = data.get("search_history", [])
            profile.viewed_items = data.get("viewed_items", [])
            profile._rebuild_preference_keywords()
            return profile
        
        return cls(user_id)


# Profile cache
_profiles: Dict[str, UserProfile] = {}

def get_user_profile(user_id: str = "default") -> UserProfile:
    """Get or load a user profile."""
    if user_id not in _profiles:
        _profiles[user_id] = UserProfile.load(user_id)
    return _profiles[user_id]


if __name__ == "__main__":
    # Demo
    profile = UserProfile("test_user")
    
    # Simulate interactions
    profile.update_from_search({"genre": "thriller", "language": "Hindi", "mood": "action"})
    profile.update_from_search({"genre": "horror", "language": "Tamil", "mood": "scary"})
    profile.update_from_search({"genre": "thriller", "language": "Hindi"})
    profile.update_from_search({"genre": "comedy", "mood": "happy"})
    profile.record_like({"id": 1, "title": "Tumbbad", "genres": "Horror-Fantasy", "language": "Hindi"})
    
    print(f"Summary: {profile.get_summary()}")
    print(f"Genre score for 'Horror-Thriller': {profile.get_genre_score('Horror-Thriller'):.2f}")
    print(f"Genre score for 'Romance-Drama': {profile.get_genre_score('Romance-Drama'):.2f}")
    print(f"Language score for 'Hindi': {profile.get_language_score('Hindi'):.2f}")
    print(f"Language score for 'Korean': {profile.get_language_score('Korean'):.2f}")
    print(f"Top genres: {profile.get_top_genres()}")
    print(f"Preference keywords: {profile.get_preference_keywords()}")
    
    # Save and reload
    profile.save("data/profiles")
    reloaded = UserProfile.load("test_user", "data/profiles")
    print(f"\nReloaded summary: {reloaded.get_summary()}")
