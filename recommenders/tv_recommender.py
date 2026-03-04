"""
TV Show Recommendation System with Semantic Embeddings
Provides content-based TV show recommendations.
"""

import pandas as pd
import numpy as np
import os
import difflib
from typing import List, Dict, Optional

try:
    from sentence_transformers import SentenceTransformer
    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    HAS_SENTENCE_TRANSFORMERS = False
    print("⚠ Install: pip install sentence-transformers")


class TVRecommender:
    """
    TV show recommendation system using semantic embeddings.
    
    Features:
    - Content-based similarity search
    - Title fuzzy matching
    - Genre and mood filtering
    """
    
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        """Initialize the recommender."""
        self.model_name = model_name
        self.model = None
        self.df = None
        self.embeddings = None
        self.title_to_idx = {}
        
        if HAS_SENTENCE_TRANSFORMERS:
            print(f"Loading embedding model: {model_name}...")
            self.model = SentenceTransformer(model_name)
            print("✓ TV Recommender model loaded")
    
    def load_data(self, csv_path: str, embeddings_path: str = None):
        """Load TV shows dataset and embeddings."""
        print(f"Loading TV shows from {csv_path}...")
        self.df = pd.read_csv(csv_path)
        print(f"✓ Loaded {len(self.df)} TV shows")
        
        # Build title index for fast lookup
        self.title_to_idx = {
            str(title).lower(): idx 
            for idx, title in enumerate(self.df['title'])
        }
        
        # Load embeddings if provided
        if embeddings_path and os.path.exists(embeddings_path):
            self.embeddings = np.load(embeddings_path)
            print(f"✓ Loaded embeddings: {self.embeddings.shape}")
        else:
            print("⚠ No embeddings loaded")
    
    def find_show(self, title: str) -> Optional[int]:
        """Find TV show by title with fuzzy matching."""
        title_lower = title.lower().strip()
        
        # Exact match
        if title_lower in self.title_to_idx:
            return self.title_to_idx[title_lower]
        
        # Fuzzy match
        matches = []
        for idx, row in self.df.iterrows():
            show_title = str(row['title']).lower()
            ratio = difflib.SequenceMatcher(None, title_lower, show_title).ratio()
            
            if title_lower in show_title or ratio > 0.8:
                matches.append((idx, ratio))
        
        if matches:
            matches.sort(key=lambda x: x[1], reverse=True)
            return matches[0][0]
        
        return None
    
    def search(self, query: str, top_k: int = 10, 
               min_rating: float = 6.0) -> List[Dict]:
        """
        Search for TV shows matching a query or show title.
        
        Args:
            query: TV show title or natural language description
            top_k: Number of results to return
            min_rating: Minimum rating filter
            
        Returns:
            List of matching TV shows with scores
        """
        if self.embeddings is None or self.model is None:
            return [{"error": "Embeddings or model not loaded"}]
        
        # Check if it's a show title search
        query_idx = self.find_show(query)
        
        if query_idx is not None:
            return self._get_similar_shows(query_idx, top_k, min_rating)
        else:
            return self._semantic_search(query, top_k, min_rating)
    
    def _get_similar_shows(self, query_idx: int, top_k: int, 
                           min_rating: float) -> List[Dict]:
        """Find TV shows similar to a given show."""
        query_embedding = self.embeddings[query_idx].reshape(1, -1)
        
        # Calculate cosine similarity
        similarities = np.dot(self.embeddings, query_embedding.T).flatten()
        norms = np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(query_embedding)
        similarities = similarities / (norms + 1e-10)
        
        # Exclude query show
        similarities[query_idx] = -np.inf
        
        # Apply rating filter
        if min_rating > 0 and 'vote_average' in self.df.columns:
            for i in range(len(self.df)):
                rating = self.df.iloc[i].get('vote_average')
                if pd.isna(rating) or rating < min_rating:
                    similarities[i] *= 0.5
        
        # Get top results
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        return self._format_results(top_indices, similarities)
    
    def _semantic_search(self, query: str, top_k: int, 
                         min_rating: float) -> List[Dict]:
        """Search using natural language query."""
        query_embedding = self.model.encode([query])[0]
        
        # Calculate cosine similarity
        similarities = np.dot(self.embeddings, query_embedding)
        norms = np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(query_embedding)
        similarities = similarities / (norms + 1e-10)
        
        # Apply rating filter
        if min_rating > 0 and 'vote_average' in self.df.columns:
            for i in range(len(self.df)):
                rating = self.df.iloc[i].get('vote_average')
                if pd.isna(rating) or rating < min_rating:
                    similarities[i] *= 0.5
        
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        return self._format_results(top_indices, similarities)
    
    def _format_results(self, indices, scores) -> List[Dict]:
        """Format results into dictionaries."""
        results = []
        for idx in indices:
            if scores[idx] <= 0:
                continue
            
            row = self.df.iloc[idx]
            results.append({
                "title": row.get('title', ''),
                "year": row.get('first_air_date', row.get('year', '')),
                "genres": row.get('genres', ''),
                "rating": float(row['vote_average']) if pd.notna(row.get('vote_average')) else None,
                "overview": str(row.get('overview', ''))[:150] + '...' if pd.notna(row.get('overview')) else None,
                "score": float(scores[idx]),
                "index": int(idx),
                "poster_path": row.get('poster_path', None),
                "tmdb_id": int(row['tmdb_id']) if pd.notna(row.get('tmdb_id')) else (int(row['id']) if pd.notna(row.get('id')) else None),
                "seasons": int(row['number_of_seasons']) if pd.notna(row.get('number_of_seasons')) else None,
                "status": row.get('status', None)
            })
        
        return results
    
    def get_genre_recommendations(self, genre: str, top_k: int = 10) -> List[Dict]:
        """Get recommendations for a specific genre."""
        return self._semantic_search(f"{genre} TV series", top_k, min_rating=6.5)


def main():
    """Test the TV recommender."""
    import argparse
    
    parser = argparse.ArgumentParser(description="TV Show Recommender")
    parser.add_argument("--shows", default="../data/tv_shows/tv_shows.csv")
    parser.add_argument("--embeddings", default="../data/tv_shows/embeddings.npy")
    parser.add_argument("--query", type=str, help="Search query or show title")
    
    args = parser.parse_args()
    
    recommender = TVRecommender()
    recommender.load_data(args.shows, args.embeddings)
    
    if args.query:
        print(f"\n🔍 Searching for: '{args.query}'")
        results = recommender.search(args.query)
        for i, r in enumerate(results, 1):
            print(f"{i}. {r['title']} ({r['year']}) - ⭐{r['rating']}")


if __name__ == "__main__":
    main()
