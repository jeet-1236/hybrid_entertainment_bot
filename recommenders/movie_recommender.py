"""
Movie Recommendation System with Semantic Embeddings
Provides content-based and mood-based movie recommendations.
"""

import pandas as pd
import numpy as np
import re
import difflib
import os
from typing import List, Dict, Optional

try:
    from sentence_transformers import SentenceTransformer
    from sklearn.metrics.pairwise import cosine_similarity
    HAS_DEPENDENCIES = True
except ImportError:
    HAS_DEPENDENCIES = False
    print("⚠ Install: pip install sentence-transformers scikit-learn")


class MovieRecommender:
    """
    Movie recommendation system using semantic embeddings.
    
    Features:
    - Content-based similarity search
    - Mood-based recommendations
    - Title fuzzy matching
    - Genre boosting
    """
    
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        """Initialize the recommender."""
        self.model_name = model_name
        self.model = None
        self.df = None
        self.embeddings = None
        self.title_to_idx = {}
        self.all_genres = []
        
        if HAS_DEPENDENCIES:
            print(f"Loading embedding model: {model_name}...")
            self.model = SentenceTransformer(model_name)
            print("✓ Model loaded")
    
    def load_data(self, csv_path: str, embeddings_path: str = None):
        """Load movie dataset and embeddings."""
        print(f"Loading movies from {csv_path}...")
        self.df = pd.read_csv(csv_path)
        print(f"✓ Loaded {len(self.df)} movies")
        
        # Build title index
        self.title_to_idx = {
            str(title).lower(): idx 
            for idx, title in enumerate(self.df['title'])
        }
        
        # Extract genres
        self._extract_genres()
        
        # Load embeddings if provided
        if embeddings_path and os.path.exists(embeddings_path):
            self.embeddings = np.load(embeddings_path)
            print(f"✓ Loaded embeddings: {self.embeddings.shape}")
        else:
            print("⚠ No embeddings loaded - run generate_embeddings() first")
    
    def _extract_genres(self):
        """Extract unique genres from dataset."""
        all_genres = set()
        for genres in self.df['genres'].dropna():
            for genre in str(genres).split('-'):
                g = genre.strip().lower()
                if g:
                    all_genres.add(g)
        self.all_genres = list(all_genres)
        print(f"✓ Found {len(self.all_genres)} unique genres")
    
    def find_movie(self, title: str, year: int = None) -> Optional[int]:
        """Find movie by title with fuzzy matching."""
        title_lower = title.lower().strip()
        
        # Exact match
        if title_lower in self.title_to_idx:
            return self.title_to_idx[title_lower]
        
        # Fuzzy match
        matches = []
        for idx, row in self.df.iterrows():
            movie_title = str(row['title']).lower()
            ratio = difflib.SequenceMatcher(None, title_lower, movie_title).ratio()
            
            if title_lower in movie_title or ratio > 0.8:
                if year and 'release_year' in self.df.columns:
                    if pd.notna(row.get('release_year')) and row['release_year'] == year:
                        return idx
                matches.append((idx, ratio))
        
        if matches:
            matches.sort(key=lambda x: x[1], reverse=True)
            return matches[0][0]
        
        return None
    
    def search(self, query: str, top_k: int = 10, 
               min_rating: float = 6.0,
               genre_boost: bool = True) -> List[Dict]:
        """
        Search for movies matching a natural language query or movie title.
        
        Args:
            query: Movie title or natural language description
            top_k: Number of results to return
            min_rating: Minimum rating filter
            genre_boost: Whether to boost similar genres
            
        Returns:
            List of matching movies with scores
        """
        if self.embeddings is None or self.model is None:
            return [{"error": "Embeddings or model not loaded"}]
        
        # Check if it's a movie title search
        query_idx = self.find_movie(query)
        
        if query_idx is not None:
            # Get similar movies to this title
            return self._get_similar_movies(query_idx, top_k, min_rating, genre_boost)
        else:
            # Semantic search with query text
            return self._semantic_search(query, top_k, min_rating)
    
    def _get_similar_movies(self, query_idx: int, top_k: int, 
                            min_rating: float, genre_boost: bool) -> List[Dict]:
        """Find movies similar to a given movie."""
        query_movie = self.df.iloc[query_idx]
        query_embedding = self.embeddings[query_idx].reshape(1, -1)
        
        # Content similarity
        similarities = cosine_similarity(query_embedding, self.embeddings)[0]
        
        # Genre boost
        if genre_boost and 'genres' in self.df.columns:
            query_genres = set(str(query_movie['genres']).lower().split('-'))
            for i in range(len(self.df)):
                if i == query_idx:
                    continue
                movie_genres = set(str(self.df.iloc[i]['genres']).lower().split('-'))
                overlap = len(query_genres.intersection(movie_genres))
                if overlap > 0:
                    similarities[i] *= (1 + overlap * 0.1)  # 10% boost per shared genre
        
        # Exclude query movie
        similarities[query_idx] = -np.inf
        
        # Apply rating filter
        if min_rating > 0 and 'vote_average' in self.df.columns:
            for i in range(len(self.df)):
                rating = self.df.iloc[i].get('vote_average')
                if pd.isna(rating) or rating < min_rating:
                    similarities[i] *= 0.5
        
        # Get top results
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            if similarities[idx] <= 0:
                continue
            
            row = self.df.iloc[idx]
            results.append({
                "title": row.get('title', ''),
                "year": int(row['release_year']) if pd.notna(row.get('release_year')) else None,
                "genres": row.get('genres', ''),
                "rating": float(row['vote_average']) if pd.notna(row.get('vote_average')) else None,
                "overview": str(row.get('overview', ''))[:150] + '...' if pd.notna(row.get('overview')) else None,
                "score": float(similarities[idx]),
                "index": int(idx),
                "poster_path": row.get('poster_path', None),
                "tmdb_id": int(row['id']) if pd.notna(row.get('id')) else (int(row['tmdb_id']) if pd.notna(row.get('tmdb_id')) else None)
            })
        
        return results
    
    def _semantic_search(self, query: str, top_k: int, min_rating: float) -> List[Dict]:
        """Search using natural language query."""
        query_embedding = self.model.encode([query])[0].reshape(1, -1)
        similarities = cosine_similarity(query_embedding, self.embeddings)[0]
        
        # Apply rating filter
        if min_rating > 0 and 'vote_average' in self.df.columns:
            for i in range(len(self.df)):
                rating = self.df.iloc[i].get('vote_average')
                if pd.isna(rating) or rating < min_rating:
                    similarities[i] *= 0.5
        
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            row = self.df.iloc[idx]
            results.append({
                "title": row.get('title', ''),
                "year": int(row['release_year']) if pd.notna(row.get('release_year')) else None,
                "genres": row.get('genres', ''),
                "rating": float(row['vote_average']) if pd.notna(row.get('vote_average')) else None,
                "overview": str(row.get('overview', ''))[:150] + '...' if pd.notna(row.get('overview')) else None,
                "score": float(similarities[idx]),
                "index": int(idx),
                "poster_path": row.get('poster_path', None),
                "tmdb_id": int(row['id']) if pd.notna(row.get('id')) else (int(row['tmdb_id']) if pd.notna(row.get('tmdb_id')) else None)
            })
        
        return results
    
    def get_mood_recommendations(self, mood: str, top_k: int = 10) -> List[Dict]:
        """Get recommendations based on mood."""
        mood_queries = {
            "mind_bending": "psychological thriller mind reality twist dream",
            "action_packed": "action adventure exciting explosive fight battle",
            "emotional": "emotional drama heartfelt touching family relationships",
            "funny": "comedy funny hilarious humor laugh",
            "romantic": "romance love passionate relationship heartwarming",
            "scary": "horror scary terrifying thriller suspense",
            "inspiring": "inspirational motivational uplifting triumph underdog",
            "thought_provoking": "philosophical deep meaningful existential thought-provoking"
        }
        
        query = mood_queries.get(mood.lower(), mood)
        return self._semantic_search(query, top_k, min_rating=6.0)


def main():
    """Test the movie recommender."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Movie Recommender")
    parser.add_argument("--movies", default="../data/movies/movies.csv")
    parser.add_argument("--embeddings", default="../data/movies/embeddings.npy")
    parser.add_argument("--query", type=str, help="Search query or movie title")
    parser.add_argument("--mood", type=str, help="Mood-based search")
    
    args = parser.parse_args()
    
    recommender = MovieRecommender()
    recommender.load_data(args.movies, args.embeddings)
    
    if args.query:
        print(f"\n🔍 Searching for: '{args.query}'")
        results = recommender.search(args.query)
        for i, r in enumerate(results, 1):
            print(f"{i}. {r['title']} ({r['year']}) - ⭐{r['rating']}")
    
    if args.mood:
        print(f"\n🎭 Mood: '{args.mood}'")
        results = recommender.get_mood_recommendations(args.mood)
        for i, r in enumerate(results, 1):
            print(f"{i}. {r['title']} ({r['year']}) - {r['genres']}")


if __name__ == "__main__":
    main()
