"""
Rebuild ChromaDB collections with FULL metadata from CSV files.

Fixes the issue where original_language, popularity, cast, director were
not indexed, causing language filters and quality scoring to fail.
"""

import sys
import os
import time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np


def rebuild_collection(db, coll_name, csv_path, emb_path, metadata_keys):
    """Rebuild a ChromaDB collection with full metadata."""
    print(f"\n{'='*50}")
    print(f"Rebuilding {coll_name}")
    print(f"{'='*50}")
    
    if not os.path.exists(csv_path):
        print(f"  [WARN] CSV not found: {csv_path}")
        return
    
    df = pd.read_csv(csv_path)
    print(f"  Loaded {len(df)} rows from CSV")
    print(f"  Columns: {list(df.columns)}")
    
    # Load embeddings if available
    embeddings = None
    if os.path.exists(emb_path):
        embeddings = np.load(emb_path)
        print(f"  Loaded {len(embeddings)} embeddings")
        
        # Ensure lengths match
        if len(embeddings) != len(df):
            min_len = min(len(embeddings), len(df))
            df = df.iloc[:min_len]
            embeddings = embeddings[:min_len]
            print(f"  [WARN] Trimmed to {min_len} to match")
    else:
        print(f"  [WARN] No embeddings at {emb_path}")
        # Generate on the fly
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer('BAAI/bge-small-en-v1.5')
        
        texts = []
        for _, row in df.iterrows():
            parts = [str(row.get('title', ''))]
            if 'overview' in row.index and pd.notna(row.get('overview')):
                parts.append(str(row['overview'])[:300])
            if 'genres' in row.index and pd.notna(row.get('genres')):
                parts.append(str(row['genres']))
            texts.append(" ".join(parts))
        
        print(f"  Generating embeddings for {len(texts)} items...")
        embeddings = model.encode(texts, show_progress_bar=True, batch_size=64)
        
        # Save embeddings for future use
        np.save(emb_path, embeddings)
        print(f"  [OK] Saved embeddings to {emb_path}")
    
    # Delete existing collection
    try:
        db.client.delete_collection(coll_name)
        print(f"  Deleted old {coll_name} collection")
    except:
        pass
    
    # Create new collection
    collection = db.client.get_or_create_collection(coll_name)
    
    # Process in batches
    batch_size = 500
    total_added = 0
    
    for i in range(0, len(df), batch_size):
        batch_df = df.iloc[i:i + batch_size]
        batch_emb = embeddings[i:i + batch_size]
        
        ids = []
        documents = []
        metadatas = []
        emb_list = batch_emb.tolist()
        
        for idx, (_, row) in enumerate(batch_df.iterrows()):
            # ID
            ids.append(f"{coll_name}_{i + idx}")
            
            # Document text
            parts = [str(row.get('title', ''))]
            if 'overview' in row.index and pd.notna(row.get('overview')):
                parts.append(str(row['overview'])[:300])
            if 'genres' in row.index and pd.notna(row.get('genres')):
                parts.append(str(row['genres']))
            documents.append(" ".join(parts))
            
            # Metadata — include ALL useful fields
            meta = {}
            for key in metadata_keys:
                if key in row.index and pd.notna(row.get(key)):
                    val = row[key]
                    if isinstance(val, (int, float, np.integer, np.floating)):
                        meta[key] = float(val) if isinstance(val, (float, np.floating)) else int(val)
                    else:
                        meta[key] = str(val)[:500]  # ChromaDB string limit
            
            # Ensure title is always present
            if 'title' not in meta:
                meta['title'] = str(row.get('title', 'Unknown'))
            
            metadatas.append(meta)
        
        collection.add(
            ids=ids,
            documents=documents,
            embeddings=emb_list,
            metadatas=metadatas
        )
        total_added += len(ids)
        
        if (i + batch_size) % 5000 == 0 or i + batch_size >= len(df):
            print(f"  Progress: {total_added}/{len(df)}")
    
    # Verify
    count = collection.count()
    sample = collection.peek(2)
    print(f"\n  [OK] {coll_name}: {count} items indexed")
    if sample.get('metadatas') and sample['metadatas']:
        print(f"  Sample metadata keys: {sorted(sample['metadatas'][0].keys())}")
        m = sample['metadatas'][0]
        print(f"  Sample: title={m.get('title','?')}, lang={m.get('original_language','?')}, genres={m.get('genres','?')}")


def main():
    from database.vector_store import VectorDB
    
    db = VectorDB("data/chromadb")
    
    # Movies — include ALL useful metadata
    movie_keys = [
        'title', 'genres', 'original_language', 'overview', 'popularity',
        'poster_path', 'year', 'vote_average', 'cast', 'director', 'keywords',
        'source'
    ]
    movie_csv = 'data/movies/movies_merged.csv'
    if not os.path.exists(movie_csv):
        movie_csv = 'data/movies/movies.csv'
    rebuild_collection(
        db, 'movies',
        movie_csv,
        'data/movies/embeddings.npy',
        movie_keys
    )
    
    # TV Shows
    tv_keys = [
        'title', 'genres', 'original_language', 'overview', 'popularity',
        'poster_path', 'first_air_date', 'vote_average', 'vote_count',
        'tmdb_id', 'type', 'number_of_seasons', 'release_year'
    ]
    rebuild_collection(
        db, 'tv_shows',
        'data/tv_shows/tv_shows.csv',
        'data/tv_shows/embeddings.npy',
        tv_keys
    )
    
    # Songs
    song_csv = 'data/songs/songs_merged.csv'
    if not os.path.exists(song_csv):
        for alt in ['data/music/songs.csv', 'data/songs/songs.csv']:
            if os.path.exists(alt):
                song_csv = alt
                break
    
    if os.path.exists(song_csv):
        song_keys = [
            'title', 'artist', 'genre', 'popularity', 'danceability',
            'energy', 'valence', 'topic', 'year'
        ]
        rebuild_collection(
            db, 'songs',
            song_csv,
            'data/songs/embeddings.npy',
            song_keys
        )
    
    print(f"\n{'='*50}")
    print("[DONE] ChromaDB rebuild complete!")
    print(f"{'='*50}")


if __name__ == "__main__":
    start = time.time()
    main()
    print(f"\nTotal time: {time.time() - start:.1f}s")
