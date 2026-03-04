"""Diagnose recommendation quality issues."""
import sys
sys.path.insert(0, '.')
from database.vector_store import get_vector_db

db = get_vector_db('data/chromadb')

# Check collection sizes
print("=" * 60)
print("CHROMADB COLLECTION STATUS")
print("=" * 60)

for coll_name in ['movies', 'tv_shows', 'songs']:
    count = db.get_collection_count(coll_name)
    print(f"\n{coll_name}: {count} items")
    
    if count > 0:
        coll = db.client.get_collection(coll_name)
        sample = coll.peek(3)
        
        if sample.get('metadatas'):
            for i, m in enumerate(sample['metadatas'][:3]):
                title = m.get('title', m.get('track_name', '???'))
                genres = m.get('genres', m.get('genre', '???'))
                lang = m.get('language', m.get('original_language', '???'))
                rating = m.get('vote_average', m.get('rating', '???'))
                year = m.get('year', m.get('release_year', '???'))
                print(f"  [{i}] title={title}, genres={genres}, lang={lang}, rating={rating}, year={year}")
        
        # Check metadata keys
        if sample.get('metadatas') and sample['metadatas']:
            keys = set(sample['metadatas'][0].keys())
            print(f"  Metadata keys: {sorted(keys)}")

# Test a sample search
print("\n" + "=" * 60)
print("SAMPLE SEARCH: 'hindi thriller movie'")
print("=" * 60)

from sentence_transformers import SentenceTransformer
model = SentenceTransformer('all-MiniLM-L6-v2')
query_emb = model.encode("hindi thriller movie")

for coll_name in ['movies', 'tv_shows']:
    count = db.get_collection_count(coll_name)
    if count > 0:
        results = db.search(coll_name, query_emb, top_k=3)
        print(f"\n{coll_name} results:")
        for r in results:
            title = r.get('title', '???')
            score = r.get('score', 0)
            genres = r.get('genres', '???')
            lang = r.get('language', '???')
            print(f"  {title} (score={score:.3f}, genres={genres}, lang={lang})")

# Check file-based recommenders
print("\n" + "=" * 60)
print("FILE-BASED RECOMMENDER CHECK")
print("=" * 60)

import os
for name, path in [
    ("Movies CSV", "data/movies/movies.csv"),
    ("Movies embeddings", "data/movies/embeddings.npy"),
    ("TV CSV", "data/tv_shows/tv_shows.csv"),
    ("TV embeddings", "data/tv_shows/embeddings.npy"),
    ("Songs CSV", "data/songs/songs.csv"),
]:
    exists = os.path.exists(path)
    if exists:
        size_mb = os.path.getsize(path) / (1024*1024)
        print(f"  {name}: EXISTS ({size_mb:.1f} MB)")
    else:
        print(f"  {name}: MISSING")
