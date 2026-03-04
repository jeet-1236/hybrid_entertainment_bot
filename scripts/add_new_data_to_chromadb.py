"""
Generate embeddings for newly collected data and add to ChromaDB.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from database.vector_store import VectorDB


def generate_and_add_movies(db: VectorDB, csv_path: str, model: SentenceTransformer):
    """Generate embeddings for new movies and add to ChromaDB."""
    print("\n" + "="*60)
    print("Processing New Movies")
    print("="*60)
    
    if not os.path.exists(csv_path):
        print(f"File not found: {csv_path}")
        return
    
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} movies")
    
    # Create texts for embedding
    texts = []
    for _, row in df.iterrows():
        parts = []
        if pd.notna(row.get('title')):
            parts.append(str(row['title']))
        if pd.notna(row.get('genres')):
            parts.append(f"genres: {row['genres']}")
        if pd.notna(row.get('overview')):
            parts.append(str(row['overview'])[:300])
        text = " | ".join(parts) if parts else "movie"
        texts.append(text)
    
    # Generate embeddings
    print("Generating embeddings...")
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=64)
    print(f"Generated embeddings: {embeddings.shape}")
    
    # Prepare metadata
    existing_count = db.get_collection_count("movies")
    ids = [f"movie_{existing_count + i}" for i in range(len(df))]
    
    metadatas = []
    for _, row in df.iterrows():
        meta = {
            "title": str(row.get('title', ''))[:200],
            "year": int(row['release_year']) if pd.notna(row.get('release_year')) else 0,
            "genres": str(row.get('genres', ''))[:200],
            "rating": float(row['vote_average']) if pd.notna(row.get('vote_average')) else 0.0,
            "overview": str(row.get('overview', ''))[:500],
            "tmdb_id": int(row['id']) if pd.notna(row.get('id')) else 0,
            "poster_path": str(row.get('poster_path', '')) if pd.notna(row.get('poster_path')) else "",
            "type": "movie",
            "is_new": True
        }
        metadatas.append(meta)
    
    # Add to ChromaDB
    db.add_items("movies", ids, embeddings, metadatas)
    print(f"✓ Added {len(df)} new movies to ChromaDB")


def generate_and_add_tv_shows(db: VectorDB, csv_path: str, model: SentenceTransformer):
    """Generate embeddings for new TV shows and add to ChromaDB."""
    print("\n" + "="*60)
    print("Processing New TV Shows")
    print("="*60)
    
    if not os.path.exists(csv_path):
        print(f"File not found: {csv_path}")
        return
    
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} TV shows")
    
    # Create texts for embedding
    texts = []
    for _, row in df.iterrows():
        parts = []
        if pd.notna(row.get('title')):
            parts.append(str(row['title']))
        if pd.notna(row.get('genres')):
            parts.append(f"genres: {row['genres']}")
        if pd.notna(row.get('overview')):
            parts.append(str(row['overview'])[:300])
        text = " | ".join(parts) if parts else "tv show"
        texts.append(text)
    
    # Generate embeddings
    print("Generating embeddings...")
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=64)
    print(f"Generated embeddings: {embeddings.shape}")
    
    # Prepare metadata
    existing_count = db.get_collection_count("tv_shows")
    ids = [f"tv_{existing_count + i}" for i in range(len(df))]
    
    metadatas = []
    for _, row in df.iterrows():
        meta = {
            "title": str(row.get('title', ''))[:200],
            "year": int(row['year']) if pd.notna(row.get('year')) else 0,
            "genres": str(row.get('genres', ''))[:200],
            "rating": float(row['vote_average']) if pd.notna(row.get('vote_average')) else 0.0,
            "overview": str(row.get('overview', ''))[:500],
            "tmdb_id": int(row['id']) if pd.notna(row.get('id')) else 0,
            "poster_path": str(row.get('poster_path', '')) if pd.notna(row.get('poster_path')) else "",
            "type": "tv",
            "is_new": True
        }
        metadatas.append(meta)
    
    # Add to ChromaDB
    db.add_items("tv_shows", ids, embeddings, metadatas)
    print(f"✓ Added {len(df)} new TV shows to ChromaDB")


def generate_and_add_songs(db: VectorDB, csv_path: str, model: SentenceTransformer):
    """Generate embeddings for new songs and add to ChromaDB."""
    print("\n" + "="*60)
    print("Processing New Songs")
    print("="*60)
    
    if not os.path.exists(csv_path):
        print(f"File not found: {csv_path}")
        return
    
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} songs")
    
    # Create texts for embedding
    texts = []
    for _, row in df.iterrows():
        parts = []
        if pd.notna(row.get('track_name')):
            parts.append(str(row['track_name']))
        if pd.notna(row.get('artist_name')):
            parts.append(f"by {row['artist_name']}")
        if pd.notna(row.get('genre')):
            parts.append(f"genre: {row['genre']}")
        text = " | ".join(parts) if parts else "song"
        texts.append(text)
    
    # Generate embeddings
    print("Generating embeddings...")
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=64)
    print(f"Generated embeddings: {embeddings.shape}")
    
    # Prepare metadata
    existing_count = db.get_collection_count("songs")
    ids = [f"song_{existing_count + i}" for i in range(len(df))]
    
    metadatas = []
    for _, row in df.iterrows():
        meta = {
            "title": str(row.get('track_name', ''))[:200],
            "artist": str(row.get('artist_name', ''))[:200],
            "year": int(row['year']) if pd.notna(row.get('year')) else 0,
            "genre": str(row.get('genre', ''))[:100],
            "popularity": float(row['popularity']) if pd.notna(row.get('popularity')) else 0.0,
            "type": "song",
            "source": str(row.get('source', 'new'))[:50],
            "is_new": True
        }
        metadatas.append(meta)
    
    # Add to ChromaDB
    db.add_items("songs", ids, embeddings, metadatas)
    print(f"✓ Added {len(df)} new songs to ChromaDB")


def main():
    print("="*60)
    print("Adding New Data to ChromaDB")
    print("="*60)
    
    # Initialize
    db = VectorDB("data/chromadb")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    print("✓ Model loaded")
    
    # Process each data type
    generate_and_add_movies(db, "data/movies/new_movies.csv", model)
    generate_and_add_tv_shows(db, "data/tv_shows/new_tv_shows.csv", model)
    generate_and_add_songs(db, "data/music/new_songs.csv", model)
    
    # Summary
    print("\n" + "="*60)
    print("Summary")
    print("="*60)
    for name in db.list_collections():
        count = db.get_collection_count(name)
        print(f"  {name}: {count:,} items")


if __name__ == "__main__":
    main()
