"""
Generate embeddings for merged movies and songs datasets.
Uses all-MiniLM-L6-v2 with enriched embedding text.

Usage:
    python scripts/generate_all_embeddings.py              # Both movies + songs
    python scripts/generate_all_embeddings.py --movies      # Movies only
    python scripts/generate_all_embeddings.py --songs       # Songs only
"""

import pandas as pd
import numpy as np
import os, sys, time, argparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

from sentence_transformers import SentenceTransformer


def generate_embeddings(csv_path, output_path, text_column='embedding_text',
                        fallback_columns=None, model=None, batch_size=256):
    """Generate embeddings for a CSV file.
    
    Args:
        csv_path: Path to CSV
        output_path: Where to save .npy embeddings
        text_column: Column containing text to embed
        fallback_columns: If text_column doesn't exist, concatenate these
        model: SentenceTransformer model (shared across calls)
        batch_size: Encoding batch size
    """
    print(f"\n{'='*60}")
    print(f"Generating embeddings for: {csv_path}")
    print(f"{'='*60}")
    
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df):,} rows")
    
    # Get texts to embed
    if text_column in df.columns:
        texts = df[text_column].astype(str).tolist()
        print(f"Using '{text_column}' column")
    elif fallback_columns:
        # Build text from multiple columns
        def row_text(row):
            parts = []
            for col in fallback_columns:
                val = str(row.get(col, ''))
                if val and val.strip() and val != 'nan':
                    parts.append(val.strip())
            return ' '.join(parts) if parts else str(row.get('title', 'unknown'))
        
        texts = df.apply(row_text, axis=1).tolist()
        print(f"Using fallback columns: {fallback_columns}")
    else:
        raise ValueError(f"No '{text_column}' column and no fallback specified")
    
    # Clean texts (replace empty with title)
    for i, t in enumerate(texts):
        if not t.strip() or t == 'nan':
            texts[i] = str(df.iloc[i].get('title', 'unknown'))
    
    print(f"Encoding {len(texts):,} texts (batch_size={batch_size})...")
    start = time.time()
    
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True  # L2 normalize for cosine similarity
    )
    
    elapsed = time.time() - start
    print(f"Encoding done in {elapsed:.1f}s ({len(texts)/elapsed:.0f} items/sec)")
    print(f"Embedding shape: {embeddings.shape}")
    
    # Save
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    np.save(output_path, embeddings)
    size_mb = os.path.getsize(output_path) / 1e6
    print(f"[OK] Saved to {output_path} ({size_mb:.1f} MB)")
    
    return embeddings


def main():
    parser = argparse.ArgumentParser(description="Generate embeddings for merged datasets")
    parser.add_argument('--movies', action='store_true', help='Generate movie embeddings only')
    parser.add_argument('--songs', action='store_true', help='Generate song embeddings only')
    parser.add_argument('--batch-size', type=int, default=256, help='Batch size')
    args = parser.parse_args()
    
    # If neither flag, do both
    do_movies = args.movies or (not args.movies and not args.songs)
    do_songs = args.songs or (not args.movies and not args.songs)
    
    # Load model once (shared)
    # bge-small-en-v1.5: 33M params, 384-dim — retrieval-optimized
    # Same dim as MiniLM but trained specifically for retrieval tasks
    # Much faster than bge-base (4x) while nearly as accurate
    print("Loading SentenceTransformer model (BAAI/bge-small-en-v1.5)...")
    model = SentenceTransformer('BAAI/bge-small-en-v1.5')
    print("[OK] Model loaded")
    
    total_start = time.time()
    
    if do_movies:
        # Use merged if available, else original
        movie_csv = "data/movies/movies_merged.csv"
        if not os.path.exists(movie_csv):
            movie_csv = "data/movies/movies.csv"
        
        generate_embeddings(
            csv_path=movie_csv,
            output_path="data/movies/embeddings.npy",
            text_column='embedding_text',
            fallback_columns=['title', 'genres', 'overview', 'director', 'cast'],
            model=model,
            batch_size=args.batch_size
        )
    
    if do_songs:
        song_csv = "data/songs/songs_merged.csv"
        if not os.path.exists(song_csv):
            song_csv = "data/music/songs.csv"
        
        generate_embeddings(
            csv_path=song_csv,
            output_path="data/songs/embeddings.npy",
            text_column='embedding_text',
            fallback_columns=['title', 'artist', 'genre', 'topic'],
            model=model,
            batch_size=args.batch_size
        )
    
    total_elapsed = time.time() - total_start
    print(f"\n{'='*60}")
    print(f"[DONE] All embedding generation complete! Total time: {total_elapsed:.1f}s")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
