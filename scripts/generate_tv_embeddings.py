"""
Generate TV Show Embeddings
Creates 384-dimensional embeddings for TV shows using all-mpnet-base-v2 model.
"""

import pandas as pd
import numpy as np
import os

def main():
    print("=" * 60)
    print("Generating TV Show Embeddings")
    print("=" * 60)
    
    # Paths
    csv_path = "data/tv_shows/tv_shows.csv"
    output_path = "data/tv_shows/embeddings.npy"
    
    # Load TV shows
    print(f"\nLoading TV shows from {csv_path}...")
    df = pd.read_csv(csv_path)
    print(f"✓ Loaded {len(df)} TV shows")
    
    # Create embedding text for each show
    print("\nCreating embedding texts...")
    texts = []
    for idx, row in df.iterrows():
        parts = []
        
        # Title (most important)
        if pd.notna(row.get('title')):
            parts.append(str(row['title']))
        
        # Genres
        if pd.notna(row.get('genres')):
            parts.append(f"genres: {row['genres']}")
        
        # Tagline
        if pd.notna(row.get('tagline')) and str(row['tagline']).strip():
            parts.append(str(row['tagline']))
        
        # Overview
        if pd.notna(row.get('overview')):
            overview = str(row['overview'])[:500]  # Limit length
            parts.append(overview)
        
        # Keywords
        if pd.notna(row.get('keywords')):
            parts.append(f"keywords: {row['keywords']}")
        
        text = " | ".join(parts) if parts else "TV show"
        texts.append(text)
        
        if (idx + 1) % 2000 == 0:
            print(f"  Processed {idx + 1}/{len(df)} shows...")
    
    print(f"✓ Created {len(texts)} embedding texts")
    
    # Load the same model as movies (384-dim)
    print("\nLoading sentence-transformers model: all-MiniLM-L6-v2...")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer('all-MiniLM-L6-v2')
    print("✓ Model loaded")
    
    # Generate embeddings
    print("\nGenerating embeddings (this may take a few minutes)...")
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=64)
    print(f"✓ Generated embeddings shape: {embeddings.shape}")
    
    # Save embeddings
    np.save(output_path, embeddings)
    print(f"✓ Saved embeddings to {output_path}")
    
    print("\n" + "=" * 60)
    print("Done! TV embeddings are ready.")
    print("=" * 60)


if __name__ == "__main__":
    main()
