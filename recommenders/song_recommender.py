"""
Song Recommendation System using Embeddings
Creates embeddings for songs and provides semantic search for natural language queries.
"""

import pandas as pd
import numpy as np
import os
import pickle
from typing import List, Dict, Optional, Tuple
import re

# Try to import embedding libraries
try:
    from sentence_transformers import SentenceTransformer
    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    HAS_SENTENCE_TRANSFORMERS = False
    print("⚠ sentence-transformers not installed. Run: pip install sentence-transformers")


class SongRecommender:
    """
    Song recommendation system using semantic embeddings.
    
    Supports:
    - Natural language queries ("something happy and upbeat")
    - Mood-based search ("sad songs about heartbreak")
    - Genre filtering ("bollywood romantic songs")
    - Similar song finding
    """
    
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        """
        Initialize the recommender.
        
        Args:
            model_name: Sentence transformer model to use
        """
        self.model_name = model_name
        self.model = None
        self.songs_df = None
        self.embeddings = None
        self.index_to_id = None
        self.popularity_scores = None  # Normalized popularity (0-1) based on views
        
        if HAS_SENTENCE_TRANSFORMERS:
            print(f"Loading embedding model: {model_name}...")
            self.model = SentenceTransformer(model_name)
            print("✓ Model loaded")
        else:
            print("⚠ Cannot load model - sentence-transformers not installed")
    
    def load_songs(self, filepath: str):
        """Load songs dataset."""
        print(f"Loading songs from {filepath}...")
        self.songs_df = pd.read_csv(filepath)
        print(f"✓ Loaded {len(self.songs_df)} songs")
        
        # Create index mapping
        self.index_to_id = {i: i for i in range(len(self.songs_df))}
        
        # Compute normalized popularity scores (0-1) based on views
        self._compute_popularity_scores()
    
    def _compute_popularity_scores(self):
        """Compute normalized popularity scores from views (0-1 range)."""
        if 'views' in self.songs_df.columns:
            views = self.songs_df['views'].fillna(0).astype(float)
            # Log-scale normalization to handle large view count differences
            log_views = np.log1p(views)  # log(1 + views) to handle 0s
            max_log = log_views.max()
            if max_log > 0:
                self.popularity_scores = (log_views / max_log).values
            else:
                self.popularity_scores = np.zeros(len(self.songs_df))
            
            popular_count = (self.popularity_scores > 0.5).sum()
            print(f"✓ Computed popularity scores (songs with high popularity: {popular_count})")
        else:
            self.popularity_scores = np.zeros(len(self.songs_df))
            print("⚠ No 'views' column found, popularity boost disabled")
    
    def create_embedding_text(self, row) -> str:
        """Create rich text for embedding a song."""
        parts = []
        
        # Title and artist (most important)
        parts.append(f"Song: {row.get('track_name', row.get('title', ''))}")
        parts.append(f"Artist: {row.get('artist_name', row.get('artist', ''))}")
        
        # Genre
        genre = row.get("genre", "")
        if pd.notna(genre) and genre:
            parts.append(f"Genre: {genre}")
        
        # Mood/topic
        topic = row.get("topic", "")
        if pd.notna(topic) and topic and topic != "unknown":
            parts.append(f"Mood: {topic}")
        
        # Features as descriptive text
        valence = row.get("valence", 0.5)
        energy = row.get("energy", 0.5)
        
        if pd.notna(valence):
            if valence > 0.7:
                parts.append("This is a happy, positive song")
            elif valence < 0.3:
                parts.append("This is a sad, melancholic song")
        
        if pd.notna(energy):
            if energy > 0.7:
                parts.append("High energy, upbeat")
            elif energy < 0.3:
                parts.append("Calm, relaxed")
        
        # Lyrics (truncated)
        lyrics = str(row.get("lyrics", ""))
        if len(lyrics) > 100:
            # Clean lyrics
            lyrics = re.sub(r'\[.*?\]', '', lyrics)  # Remove annotations
            lyrics = lyrics[:1500]  # Truncate
            parts.append(f"Lyrics: {lyrics}")
        
        return " | ".join(parts)
    
    def generate_embeddings(self, batch_size: int = 64, save_path: str = "song_embeddings.npy"):
        """
        Generate embeddings for all songs.
        """
        if not self.model:
            print("✗ No embedding model loaded")
            return
        
        if self.songs_df is None:
            print("✗ No songs loaded")
            return
        
        print(f"\n{'='*60}")
        print(f"Generating embeddings for {len(self.songs_df)} songs...")
        print(f"{'='*60}\n")
        
        # Create embedding texts
        print("Creating embedding texts...")
        texts = []
        for idx, row in self.songs_df.iterrows():
            text = self.create_embedding_text(row)
            texts.append(text)
            
            if (idx + 1) % 5000 == 0:
                print(f"  Prepared: {idx + 1}/{len(self.songs_df)}")
        
        print(f"✓ Created {len(texts)} embedding texts")
        
        # Generate embeddings in batches
        print("\nGenerating embeddings (this may take a few minutes)...")
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            batch_embeddings = self.model.encode(batch, show_progress_bar=False)
            all_embeddings.append(batch_embeddings)
            
            if (i + batch_size) % 5000 == 0 or i + batch_size >= len(texts):
                print(f"  Embedded: {min(i+batch_size, len(texts))}/{len(texts)}")
        
        self.embeddings = np.vstack(all_embeddings)
        print(f"\n✓ Generated embeddings shape: {self.embeddings.shape}")
        
        # Save embeddings
        np.save(save_path, self.embeddings)
        print(f"✓ Saved embeddings to {save_path}")
        
        return self.embeddings
    
    def load_embeddings(self, filepath: str):
        """Load pre-computed embeddings."""
        print(f"Loading embeddings from {filepath}...")
        self.embeddings = np.load(filepath)
        print(f"✓ Loaded embeddings shape: {self.embeddings.shape}")
    
    def search(self, query: str, top_k: int = 10, 
               genre_filter: str = None,
               mood_filter: str = None,
               popularity_boost: float = 0.3) -> List[Dict]:
        """
        Search for songs matching a natural language query.
        
        Args:
            query: Natural language query (e.g., "happy upbeat dance music")
            top_k: Number of results to return
            genre_filter: Optional genre filter
            mood_filter: Optional mood filter
            popularity_boost: Weight for popularity (0-1). Higher values favor famous songs.
                              0 = pure semantic matching, 1 = heavy popularity bias.
                              Default 0.3 gives slight preference to popular songs.
            
        Returns:
            List of matching songs with scores
        """
        if not self.model or self.embeddings is None:
            print("✗ Model or embeddings not loaded")
            return []
        
        # Encode query
        query_embedding = self.model.encode([query])[0]
        
        # Calculate semantic similarities (cosine similarity)
        similarities = np.dot(self.embeddings, query_embedding) / (
            np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(query_embedding)
        )
        
        # Apply popularity boost if available
        if self.popularity_scores is not None and popularity_boost > 0:
            # Combined score = (1 - boost) * similarity + boost * popularity
            combined_scores = (1 - popularity_boost) * similarities + popularity_boost * self.popularity_scores
        else:
            combined_scores = similarities
        
        # Get top indices based on combined scores
        top_indices = np.argsort(combined_scores)[::-1]
        
        results = []
        for idx in top_indices:
            if len(results) >= top_k:
                break
            
            row = self.songs_df.iloc[idx]
            
            # Apply filters
            if genre_filter:
                song_genre = str(row.get("genre", "")).lower()
                if genre_filter.lower() not in song_genre:
                    continue
            
            if mood_filter:
                song_topic = str(row.get("topic", "")).lower()
                if mood_filter.lower() not in song_topic:
                    continue
            
            results.append({
                "title": row.get("track_name", row.get("title", "")),
                "artist": row.get("artist_name", row.get("artist", "")),
                "genre": row.get("genre", ""),
                "year": row.get("release_date", row.get("year", "")),
                "topic": row.get("topic", ""),
                "valence": row.get("valence", 0.5),
                "energy": row.get("energy", 0.5),
                "score": float(combined_scores[idx]),
                "similarity": float(similarities[idx]),
                "popularity": float(self.popularity_scores[idx]) if self.popularity_scores is not None else 0.0,
                "views": int(row.get("views", 0)),
                "index": int(idx)
            })
        
        return results
    
    def find_similar(self, song_index: int, top_k: int = 10) -> List[Dict]:
        """Find songs similar to a given song."""
        if self.embeddings is None:
            return []
        
        song_embedding = self.embeddings[song_index]
        
        similarities = np.dot(self.embeddings, song_embedding) / (
            np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(song_embedding)
        )
        
        top_indices = np.argsort(similarities)[::-1][1:top_k+1]  # Skip self
        
        results = []
        for idx in top_indices:
            row = self.songs_df.iloc[idx]
            results.append({
                "title": row.get("track_name", row.get("title", "")),
                "artist": row.get("artist_name", row.get("artist", "")),
                "genre": row.get("genre", ""),
                "score": float(similarities[idx]),
                "index": int(idx)
            })
        
        return results
    
    def get_mood_recommendations(self, mood: str, top_k: int = 10, popularity_boost: float = 0.3) -> List[Dict]:
        """
        Get recommendations based on mood keywords.
        
        Supported moods: happy, sad, romantic, energetic, calm, party
        
        Args:
            popularity_boost: Weight for popularity (0-1). Higher values favor famous songs.
        """
        mood_queries = {
            "happy": "happy upbeat positive cheerful joyful bright",
            "sad": "sad melancholic heartbreak emotional crying tears",
            "romantic": "love romantic passionate heart soul together forever",
            "energetic": "high energy fast powerful intense exciting pump",
            "calm": "calm relaxing peaceful gentle soft quiet mellow",
            "party": "party dance club fun celebration night weekend"
        }
        
        query = mood_queries.get(mood.lower(), mood)
        return self.search(query, top_k=top_k, popularity_boost=popularity_boost)


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Song Recommendation System")
    parser.add_argument("--songs", type=str, default="songs_quality_dataset.csv",
                       help="Path to songs CSV")
    parser.add_argument("--embeddings", type=str, default="song_embeddings.npy",
                       help="Path to embeddings file")
    parser.add_argument("--generate", action="store_true",
                       help="Generate new embeddings")
    parser.add_argument("--query", type=str, default=None,
                       help="Search query")
    parser.add_argument("--mood", type=str, default=None,
                       help="Mood-based search (happy, sad, romantic, etc.)")
    
    args = parser.parse_args()
    
    # Initialize recommender
    recommender = SongRecommender()
    
    # Load songs
    recommender.load_songs(args.songs)
    
    if args.generate:
        # Generate embeddings
        recommender.generate_embeddings(save_path=args.embeddings)
    else:
        # Load existing embeddings
        if os.path.exists(args.embeddings):
            recommender.load_embeddings(args.embeddings)
        else:
            print(f"Embeddings file not found: {args.embeddings}")
            print("Run with --generate to create embeddings")
            return
    
    # Search if query provided
    if args.query:
        print(f"\n🔍 Searching for: '{args.query}'")
        results = recommender.search(args.query, top_k=10)
        print_results(results)
    
    if args.mood:
        print(f"\n🎭 Mood-based search: '{args.mood}'")
        results = recommender.get_mood_recommendations(args.mood, top_k=10)
        print_results(results)


def print_results(results: List[Dict]):
    """Pretty print search results."""
    print(f"\nFound {len(results)} results:\n")
    for i, r in enumerate(results, 1):
        views_str = f"{r.get('views', 0):,}" if r.get('views', 0) > 0 else "N/A"
        print(f"{i}. {r['title']} - {r['artist']}")
        print(f"   Genre: {r['genre']} | Year: {r['year']} | Views: {views_str}")
        print(f"   Score: {r['score']:.3f} (Similarity: {r.get('similarity', r['score']):.3f})")
        print()


if __name__ == "__main__":
    main()
