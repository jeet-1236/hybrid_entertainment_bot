"""
Merge song datasets into one unified file for embedding and indexing.

Sources:
  1. data/music/songs.csv       (100K, has genre/topic/valence/energy)
  2. data/music/new_songs.csv   (10K, Spotify data with popularity)

Output: data/songs/songs_merged.csv
"""

import pandas as pd
import numpy as np
import os, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)


def load_source_1():
    """Main songs.csv — large dataset with audio features."""
    path = "data/music/songs.csv"
    df = pd.read_csv(path)
    print(f"[Source 1] songs.csv: {len(df):,} rows")
    print(f"  Columns: {list(df.columns)[:10]}")
    
    # Standardize column names
    rename_map = {}
    if 'track_name' in df.columns and 'title' not in df.columns:
        rename_map['track_name'] = 'title'
    if 'artist_name' in df.columns and 'artist' not in df.columns:
        rename_map['artist_name'] = 'artist'
    
    if rename_map:
        df = df.rename(columns=rename_map)
    
    df['source'] = 'songs_main'
    return df


def load_source_2():
    """new_songs.csv — Spotify data with popularity."""
    path = "data/music/new_songs.csv"
    if not os.path.exists(path):
        print(f"[Source 2] {path} not found, skipping")
        return pd.DataFrame()
    
    df = pd.read_csv(path)
    print(f"[Source 2] new_songs.csv: {len(df):,} rows")
    print(f"  Columns: {list(df.columns)[:10]}")
    
    # Standardize
    rename_map = {}
    if 'track_name' in df.columns and 'title' not in df.columns:
        rename_map['track_name'] = 'title'
    if 'artist_name' in df.columns and 'artist' not in df.columns:
        rename_map['artist_name'] = 'artist'
    
    if rename_map:
        df = df.rename(columns=rename_map)
    
    df['source'] = 'songs_new'
    return df


def merge_and_dedup(dfs):
    """Merge, deduplicate by title+artist."""
    merged = pd.concat(dfs, ignore_index=True)
    print(f"\nTotal after concat: {len(merged):,}")
    
    # Clean title + artist for dedup
    merged['title'] = merged['title'].astype(str).str.strip()
    merged['artist'] = merged['artist'].astype(str).str.strip()
    merged['dedup_key'] = (merged['title'].str.lower() + '|' + merged['artist'].str.lower())
    
    # Remove unknowns
    merged = merged[merged['title'].str.lower() != 'nan']
    merged = merged[merged['title'].str.lower() != 'unknown']
    merged = merged[merged['title'].str.strip() != '']
    
    # Deduplicate — prefer source with more metadata
    merged = merged.drop_duplicates(subset='dedup_key', keep='first')
    merged = merged.drop(columns=['dedup_key'])
    
    print(f"After dedup: {len(merged):,}")
    return merged


def enrich_songs(df):
    """Create embedding text for songs."""
    print("\nEnriching song metadata...")
    
    # Fill NaN
    for col in ['genre', 'topic', 'artist']:
        if col in df.columns:
            df[col] = df[col].fillna('').astype(str).replace('nan', '')
    
    for col in ['valence', 'energy', 'danceability', 'popularity']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
    
    if 'year' in df.columns:
        df['year'] = pd.to_numeric(df['year'], errors='coerce').fillna(0).astype(int)
    
    def mood_label(valence):
        """Convert valence (0-1) to mood descriptor."""
        if valence >= 0.7: return 'happy upbeat'
        elif valence >= 0.4: return 'moderate'
        elif valence >= 0.2: return 'melancholic'
        else: return 'sad dark'
    
    def energy_label(energy):
        """Convert energy (0-1) to energy descriptor."""
        if energy >= 0.7: return 'high-energy intense'
        elif energy >= 0.4: return 'moderate-energy'
        else: return 'calm relaxing'
    
    def make_embedding_text(row):
        parts = []
        
        # GENRE FIRST
        if row.get('genre') and str(row['genre']).strip():
            parts.append(f"Genre: {str(row['genre'])}.")
        
        # Title + artist
        parts.append(f"Title: {str(row['title'])}.")
        if row.get('artist') and str(row['artist']).strip():
            parts.append(f"Artist: {row['artist']}.")
        
        # Topic/theme
        if row.get('topic') and str(row['topic']).strip():
            parts.append(f"Theme: {str(row['topic'])}.")
        
        # Mood + energy (from audio features) — structured labels
        if 'valence' in row.index and row.get('valence', 0) > 0:
            parts.append(f"Mood: {mood_label(row['valence'])}.")
        if 'energy' in row.index and row.get('energy', 0) > 0:
            parts.append(f"Energy: {energy_label(row['energy'])}.")
        
        return ' '.join(parts)
    
    df['embedding_text'] = df.apply(make_embedding_text, axis=1)
    
    # Stats
    has_genre = (df['genre'].astype(str) != '').sum() if 'genre' in df.columns else 0
    has_artist = (df['artist'].astype(str) != '').sum() if 'artist' in df.columns else 0
    print(f"  Has genre:  {has_genre:,}/{len(df):,}")
    print(f"  Has artist: {has_artist:,}/{len(df):,}")
    
    return df


def main():
    start = time.time()
    
    df1 = load_source_1()
    df2 = load_source_2()
    
    dfs = [df1]
    if len(df2) > 0:
        dfs.append(df2)
    
    merged = merge_and_dedup(dfs)
    merged = enrich_songs(merged)
    
    # Sort by popularity if available
    if 'popularity' in merged.columns:
        merged = merged.sort_values('popularity', ascending=False).reset_index(drop=True)
    
    # Save
    os.makedirs("data/songs", exist_ok=True)
    out_path = "data/songs/songs_merged.csv"
    merged.to_csv(out_path, index=False)
    
    elapsed = time.time() - start
    print(f"\n{'='*50}")
    print(f"✅ Saved {len(merged):,} songs to {out_path}")
    print(f"   File size: {os.path.getsize(out_path)/1e6:.1f} MB")
    print(f"   Time: {elapsed:.1f}s")
    print(f"{'='*50}")
    
    # Stats
    if 'genre' in merged.columns:
        print(f"\nGenre distribution (top 10):")
        genre_counts = merged[merged['genre'].astype(str) != '']['genre'].value_counts().head(10)
        for g, c in genre_counts.items():
            print(f"  {g}: {c:,}")


if __name__ == "__main__":
    main()
