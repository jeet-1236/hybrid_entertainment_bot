"""
Migrate existing embeddings (NPY files) to ChromaDB.
One-time script to move movies, TV shows, and songs to vector database.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from database.vector_store import VectorDB


def migrate_movies(db: VectorDB, csv_path: str, embeddings_path: str):
    """Migrate movie embeddings to ChromaDB."""
    print("\n" + "="*60)
    print("Migrating Movies")
    print("="*60)
    
    # Load data
    df = pd.read_csv(csv_path)
    embeddings = np.load(embeddings_path)
    
    print(f"Movies: {len(df)}, Embeddings: {embeddings.shape}")
    
    # Prepare data
    ids = [f"movie_{i}" for i in range(len(df))]
    metadatas = []
    
    for idx, row in df.iterrows():
        meta = {
            "title": str(row.get('title', ''))[:200],
            "year": int(row['release_year']) if pd.notna(row.get('release_year')) else 0,
            "genres": str(row.get('genres', ''))[:200],
            "rating": float(row['vote_average']) if pd.notna(row.get('vote_average')) else 0.0,
            "overview": str(row.get('overview', ''))[:500],
            "tmdb_id": int(row['id']) if pd.notna(row.get('id')) else 0,
            "poster_path": str(row.get('poster_path', '')) if pd.notna(row.get('poster_path')) else "",
            "type": "movie"
        }
        metadatas.append(meta)
    
    # Add to ChromaDB
    db.add_items("movies", ids, embeddings, metadatas)


def migrate_tv_shows(db: VectorDB, csv_path: str, embeddings_path: str):
    """Migrate TV show embeddings to ChromaDB."""
    print("\n" + "="*60)
    print("Migrating TV Shows")
    print("="*60)
    
    # Load data
    df = pd.read_csv(csv_path)
    embeddings = np.load(embeddings_path)
    
    print(f"TV Shows: {len(df)}, Embeddings: {embeddings.shape}")
    
    # Prepare data
    ids = [f"tv_{i}" for i in range(len(df))]
    metadatas = []
    
    for idx, row in df.iterrows():
        # Handle year - could be in different columns
        year = 0
        if pd.notna(row.get('first_air_date')):
            try:
                year = int(str(row['first_air_date'])[:4])
            except:
                pass
        elif pd.notna(row.get('year')):
            year = int(row['year'])
        
        meta = {
            "title": str(row.get('title', row.get('name', '')))[:200],
            "year": year,
            "genres": str(row.get('genres', ''))[:200],
            "rating": float(row['vote_average']) if pd.notna(row.get('vote_average')) else 0.0,
            "overview": str(row.get('overview', ''))[:500],
            "tmdb_id": int(row.get('id', row.get('tmdb_id', 0))) if pd.notna(row.get('id', row.get('tmdb_id'))) else 0,
            "poster_path": str(row.get('poster_path', '')) if pd.notna(row.get('poster_path')) else "",
            "seasons": int(row['number_of_seasons']) if pd.notna(row.get('number_of_seasons')) else 0,
            "type": "tv"
        }
        metadatas.append(meta)
    
    # Add to ChromaDB
    db.add_items("tv_shows", ids, embeddings, metadatas)


def migrate_songs(db: VectorDB, csv_path: str, embeddings_path: str):
    """Migrate song embeddings to ChromaDB."""
    print("\n" + "="*60)
    print("Migrating Songs")
    print("="*60)
    
    # Load data
    df = pd.read_csv(csv_path)
    embeddings = np.load(embeddings_path)
    
    print(f"Songs: {len(df)}, Embeddings: {embeddings.shape}")
    
    # Handle size mismatch
    min_size = min(len(df), len(embeddings))
    if len(df) != len(embeddings):
        print(f"  Warning: Size mismatch. Using {min_size} items.")
        df = df.iloc[:min_size]
        embeddings = embeddings[:min_size]
    
    # Prepare data
    ids = [f"song_{i}" for i in range(len(df))]
    metadatas = []
    
    for idx, row in df.iterrows():
        year = 0
        if pd.notna(row.get('release_date')):
            try:
                year = int(str(row['release_date'])[:4])
            except:
                pass
        elif pd.notna(row.get('year')):
            try:
                year = int(row['year'])
            except:
                pass
        
        meta = {
            "title": str(row.get('track_name', row.get('title', '')))[:200],
            "artist": str(row.get('artist_name', row.get('artist', '')))[:200],
            "year": year,
            "genre": str(row.get('genre', row.get('tag', '')))[:100],
            "popularity": float(row['popularity']) if pd.notna(row.get('popularity')) else 0.0,
            "type": "song"
        }
        
        # Audio features if available
        for feat in ['danceability', 'energy', 'valence', 'tempo']:
            if pd.notna(row.get(feat)):
                meta[feat] = float(row[feat])
        
        metadatas.append(meta)
    
    # Add to ChromaDB
    db.add_items("songs", ids, embeddings, metadatas)


def main():
    print("="*60)
    print("Migrating Embeddings to ChromaDB")
    print("="*60)
    
    # Initialize ChromaDB
    db = VectorDB("data/chromadb")
    
    # Paths
    movie_csv = "data/movies/movies.csv"
    movie_emb = "data/movies/embeddings.npy"
    
    tv_csv = "data/tv_shows/tv_shows.csv"
    tv_emb = "data/tv_shows/embeddings.npy"
    
    song_csv = "data/music/songs.csv"
    song_emb = "data/music/embeddings.npy"
    
    # Migrate each collection
    if os.path.exists(movie_csv) and os.path.exists(movie_emb):
        migrate_movies(db, movie_csv, movie_emb)
    else:
        print(f"Skipping movies: files not found")
    
    if os.path.exists(tv_csv) and os.path.exists(tv_emb):
        migrate_tv_shows(db, tv_csv, tv_emb)
    else:
        print(f"Skipping TV shows: files not found")
    
    if os.path.exists(song_csv) and os.path.exists(song_emb):
        migrate_songs(db, song_csv, song_emb)
    else:
        print(f"Skipping songs: files not found")
    
    # Summary
    print("\n" + "="*60)
    print("Migration Complete!")
    print("="*60)
    for name in db.list_collections():
        count = db.get_collection_count(name)
        print(f"  {name}: {count:,} items")


if __name__ == "__main__":
    main()
