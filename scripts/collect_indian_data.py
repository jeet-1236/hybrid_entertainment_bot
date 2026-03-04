"""
Collect Indian Movies & TV Shows, Generate Embeddings, Add to ChromaDB.

This is the Phase 1 orchestrator script.
Run: python scripts/collect_indian_data.py
"""

import sys
import os
import time
import json
import numpy as np
import pandas as pd

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()


def step1_collect_data():
    """Step 1: Collect Indian movies and TV shows from TMDB."""
    print("\n" + "=" * 60)
    print("STEP 1: COLLECTING DATA FROM TMDB")
    print("=" * 60)
    
    from collectors.tmdb_collector import TMDBCollector
    
    collector = TMDBCollector()
    
    # ---- Indian Movies ----
    print("\n🎬 Collecting Indian Movies (2010-2026, all languages)...")
    indian_movies = collector.get_indian_movies(
        start_year=2010,
        end_year=2026,
        pages_per_language=25,
        fetch_credits=True
    )
    
    # ---- Latest International Movies ----
    print("\n🎬 Collecting Latest International Movies (2023-2026)...")
    latest_movies = collector.get_movies_by_year(
        start_year=2023,
        end_year=2026,
        min_vote_count=20,
        pages=20
    )
    
    # Merge and deduplicate movies
    all_movies = indian_movies + latest_movies
    seen_ids = set()
    unique_movies = []
    for m in all_movies:
        if m['id'] not in seen_ids:
            seen_ids.add(m['id'])
            unique_movies.append(m)
    
    os.makedirs("data/movies", exist_ok=True)
    movies_df = pd.DataFrame(unique_movies)
    movies_path = "data/movies/expanded_movies.csv"
    movies_df.to_csv(movies_path, index=False)
    print(f"\n✅ Saved {len(unique_movies)} movies to {movies_path}")
    
    # ---- Indian TV Shows ----
    print("\n📺 Collecting Indian TV Shows (2010-2026, all languages)...")
    indian_tv = collector.get_indian_tv_shows(
        start_year=2010,
        end_year=2026,
        pages_per_language=20,
        fetch_credits=True
    )
    
    # ---- Latest International TV ----
    print("\n📺 Collecting Latest International TV Shows (2023-2026)...")
    latest_tv = collector.get_tv_shows(
        start_year=2023,
        end_year=2026,
        min_vote_count=15,
        pages=15
    )
    
    # Merge and deduplicate TV
    all_tv = indian_tv + latest_tv
    seen_ids = set()
    unique_tv = []
    for s in all_tv:
        if s['id'] not in seen_ids:
            seen_ids.add(s['id'])
            unique_tv.append(s)
    
    os.makedirs("data/tv_shows", exist_ok=True)
    tv_df = pd.DataFrame(unique_tv)
    tv_path = "data/tv_shows/expanded_tv_shows.csv"
    tv_df.to_csv(tv_path, index=False)
    print(f"\n✅ Saved {len(unique_tv)} TV shows to {tv_path}")
    
    return movies_df, tv_df


def step2_generate_embeddings(movies_df=None, tv_df=None):
    """Step 2: Generate embeddings for newly collected data."""
    print("\n" + "=" * 60)
    print("STEP 2: GENERATING EMBEDDINGS")
    print("=" * 60)
    
    from sentence_transformers import SentenceTransformer
    
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    # Load data if not passed
    if movies_df is None:
        movies_path = "data/movies/expanded_movies.csv"
        if os.path.exists(movies_path):
            movies_df = pd.read_csv(movies_path)
        else:
            print("⚠ No movies CSV found, skipping...")
            movies_df = pd.DataFrame()
    
    if tv_df is None:
        tv_path = "data/tv_shows/expanded_tv_shows.csv"
        if os.path.exists(tv_path):
            tv_df = pd.read_csv(tv_path)
        else:
            print("⚠ No TV shows CSV found, skipping...")
            tv_df = pd.DataFrame()
    
    os.makedirs("embeddings", exist_ok=True)
    
    # ---- Movie Embeddings ----
    if len(movies_df) > 0:
        print(f"\n🧠 Generating embeddings for {len(movies_df)} movies...")
        
        movie_texts = []
        for _, row in movies_df.iterrows():
            parts = [
                str(row.get('title', '')),
                str(row.get('genres', '')),
                str(row.get('overview', ''))[:200],
                str(row.get('language', '')),
                str(row.get('director', '')),
                str(row.get('cast', ''))
            ]
            movie_texts.append(" ".join([p for p in parts if p and p != 'nan']))
        
        batch_size = 256
        movie_embeddings = []
        for i in range(0, len(movie_texts), batch_size):
            batch = movie_texts[i:i+batch_size]
            emb = model.encode(batch, show_progress_bar=False)
            movie_embeddings.append(emb)
            if (i // batch_size) % 10 == 0:
                print(f"  Batch {i//batch_size + 1}/{(len(movie_texts)-1)//batch_size + 1}")
        
        movie_embeddings = np.vstack(movie_embeddings)
        emb_path = "embeddings/expanded_movie_embeddings.npy"
        np.save(emb_path, movie_embeddings)
        print(f"  ✅ Movie embeddings: {movie_embeddings.shape} → {emb_path}")
    
    # ---- TV Show Embeddings ----
    if len(tv_df) > 0:
        print(f"\n🧠 Generating embeddings for {len(tv_df)} TV shows...")
        
        tv_texts = []
        for _, row in tv_df.iterrows():
            parts = [
                str(row.get('title', '')),
                str(row.get('genres', '')),
                str(row.get('overview', ''))[:200],
                str(row.get('language', '')),
                str(row.get('cast', ''))
            ]
            tv_texts.append(" ".join([p for p in parts if p and p != 'nan']))
        
        tv_embeddings = []
        for i in range(0, len(tv_texts), batch_size):
            batch = tv_texts[i:i+batch_size]
            emb = model.encode(batch, show_progress_bar=False)
            tv_embeddings.append(emb)
            if (i // batch_size) % 10 == 0:
                print(f"  Batch {i//batch_size + 1}/{(len(tv_texts)-1)//batch_size + 1}")
        
        tv_embeddings = np.vstack(tv_embeddings)
        emb_path = "embeddings/expanded_tv_embeddings.npy"
        np.save(emb_path, tv_embeddings)
        print(f"  ✅ TV embeddings: {tv_embeddings.shape} → {emb_path}")
    
    return True


def step3_add_to_chromadb(movies_df=None, tv_df=None):
    """Step 3: Add new data to ChromaDB."""
    print("\n" + "=" * 60)
    print("STEP 3: ADDING TO CHROMADB")
    print("=" * 60)
    
    from database.vector_store import get_vector_db
    
    db = get_vector_db("data/chromadb")
    
    # Load data if not passed
    if movies_df is None:
        movies_path = "data/movies/expanded_movies.csv"
        if os.path.exists(movies_path):
            movies_df = pd.read_csv(movies_path)
    
    if tv_df is None:
        tv_path = "data/tv_shows/expanded_tv_shows.csv"
        if os.path.exists(tv_path):
            tv_df = pd.read_csv(tv_path)
    
    # ---- Add Movies ----
    movie_emb_path = "embeddings/expanded_movie_embeddings.npy"
    if os.path.exists(movie_emb_path) and movies_df is not None and len(movies_df) > 0:
        print(f"\n📦 Adding {len(movies_df)} movies to ChromaDB...")
        movie_embeddings = np.load(movie_emb_path)
        
        batch_size = 500
        added = 0
        for i in range(0, len(movies_df), batch_size):
            batch_df = movies_df.iloc[i:i+batch_size]
            batch_emb = movie_embeddings[i:i+batch_size]
            
            ids = [f"exp_movie_{row['id']}" for _, row in batch_df.iterrows()]
            metadatas = []
            for _, row in batch_df.iterrows():
                meta = {
                    "title": str(row.get("title", "")),
                    "year": int(row.get("release_year", 0)) if pd.notna(row.get("release_year")) else 0,
                    "genres": str(row.get("genres", "")),
                    "rating": float(row.get("vote_average", 0)) if pd.notna(row.get("vote_average")) else 0.0,
                    "overview": str(row.get("overview", ""))[:500],
                    "language": str(row.get("language", "")),
                    "original_language": str(row.get("original_language", "")),
                    "region": str(row.get("region", "")),
                    "cast": str(row.get("cast", ""))[:200],
                    "director": str(row.get("director", ""))
                }
                metadatas.append(meta)
            
            try:
                db.add_items("movies", ids, batch_emb.tolist(), metadatas)
                added += len(ids)
            except Exception as e:
                print(f"  ⚠ Batch error at {i}: {e}")
        
        print(f"  ✅ Added {added} movies to ChromaDB")
    
    # ---- Add TV Shows ----
    tv_emb_path = "embeddings/expanded_tv_embeddings.npy"
    if os.path.exists(tv_emb_path) and tv_df is not None and len(tv_df) > 0:
        print(f"\n📦 Adding {len(tv_df)} TV shows to ChromaDB...")
        tv_embeddings = np.load(tv_emb_path)
        
        batch_size = 500
        added = 0
        for i in range(0, len(tv_df), batch_size):
            batch_df = tv_df.iloc[i:i+batch_size]
            batch_emb = tv_embeddings[i:i+batch_size]
            
            ids = [f"exp_tv_{row['id']}" for _, row in batch_df.iterrows()]
            metadatas = []
            for _, row in batch_df.iterrows():
                meta = {
                    "title": str(row.get("title", "")),
                    "year": int(row.get("year", 0)) if pd.notna(row.get("year")) else 0,
                    "genres": str(row.get("genres", "")),
                    "rating": float(row.get("vote_average", 0)) if pd.notna(row.get("vote_average")) else 0.0,
                    "overview": str(row.get("overview", ""))[:500],
                    "language": str(row.get("language", "")),
                    "original_language": str(row.get("original_language", "")),
                    "region": str(row.get("region", "")),
                    "cast": str(row.get("cast", ""))[:200]
                }
                metadatas.append(meta)
            
            try:
                db.add_items("tv_shows", ids, batch_emb.tolist(), metadatas)
                added += len(ids)
            except Exception as e:
                print(f"  ⚠ Batch error at {i}: {e}")
        
        print(f"  ✅ Added {added} TV shows to ChromaDB")
    
    # Print final counts
    print("\n" + "=" * 60)
    print("📊 CHROMADB COLLECTION COUNTS")
    print("=" * 60)
    for coll_name in ["movies", "tv_shows", "songs"]:
        try:
            count = db.get_collection_count(coll_name)
            print(f"  {coll_name}: {count:,}")
        except:
            print(f"  {coll_name}: (not found)")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Collect Indian data and add to ChromaDB")
    parser.add_argument("--step", type=int, default=0, help="Run specific step (1=collect, 2=embed, 3=chromadb, 0=all)")
    parser.add_argument("--skip-credits", action="store_true", help="Skip fetching cast/crew (faster)")
    args = parser.parse_args()
    
    start_time = time.time()
    
    if args.step == 0 or args.step == 1:
        movies_df, tv_df = step1_collect_data()
    else:
        movies_df, tv_df = None, None
    
    if args.step == 0 or args.step == 2:
        step2_generate_embeddings(movies_df, tv_df)
    
    if args.step == 0 or args.step == 3:
        step3_add_to_chromadb(movies_df, tv_df)
    
    elapsed = time.time() - start_time
    print(f"\n⏱ Total time: {elapsed/60:.1f} minutes")
    print("🎉 Phase 1 complete!")
