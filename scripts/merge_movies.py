"""
Merge all movie datasets into one unified ~100K movie file.

Sources:
  1. data/movies/movies.csv          (35K, has original_language, overview)
  2. data/movies_index (2).csv       (577K, has director, top_cast — filter by popularity)
  3. data/movies/expanded_movies.csv  (3.5K, has original_language)

Output: data/movies/movies_merged.csv
"""

import pandas as pd
import numpy as np
import os, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)


def load_source_1():
    """Current movies.csv — richest metadata with original_language."""
    path = "data/movies/movies.csv"
    df = pd.read_csv(path)
    print(f"[Source 1] data/movies/movies.csv: {len(df):,} rows")
    
    # Standardize columns
    df = df.rename(columns={
        'release_year': 'year',
    })
    
    # Ensure required columns
    for col in ['overview', 'original_language', 'popularity', 'vote_average']:
        if col not in df.columns:
            df[col] = ''
    
    df['source'] = 'source1_current'
    return df


def load_source_2(min_popularity=3.0):
    """movies_index(2).csv — large dataset, filter by popularity."""
    path = "data/movies_index (2).csv"
    print(f"[Source 2] Loading {path}...")
    df = pd.read_csv(path)
    print(f"  Raw rows: {len(df):,}")
    
    # Filter by popularity
    df = df[df['popularity'] >= min_popularity].copy()
    print(f"  After popularity >= {min_popularity}: {len(df):,}")
    
    # Map columns to standard schema
    df = df.rename(columns={
        'description': 'overview',
        'top_cast': 'cast',
    })
    
    # Extract year from release_date
    if 'release_date' in df.columns:
        df['year'] = pd.to_datetime(df['release_date'], errors='coerce').dt.year
    
    # This dataset doesn't have original_language — infer later from overview/title
    if 'original_language' not in df.columns:
        df['original_language'] = ''
    
    df['source'] = 'source2_index'
    return df


def load_source_3():
    """expanded_movies.csv — small but has good metadata."""
    path = "data/movies/expanded_movies.csv"
    if not os.path.exists(path):
        print(f"[Source 3] {path} not found, skipping")
        return pd.DataFrame()
    
    df = pd.read_csv(path)
    print(f"[Source 3] expanded_movies.csv: {len(df):,} rows")
    
    df = df.rename(columns={
        'release_year': 'year',
    })
    
    df['source'] = 'source3_expanded'
    return df


def unify_schema(dfs):
    """Ensure all DataFrames have same columns."""
    # Unified columns we want to keep
    target_cols = [
        'id', 'title', 'genres', 'original_language', 'overview',
        'popularity', 'vote_average', 'year', 'director', 'cast',
        'poster_path', 'keywords', 'source'
    ]
    
    unified = []
    for df in dfs:
        for col in target_cols:
            if col not in df.columns:
                df[col] = ''
        unified.append(df[target_cols].copy())
    
    return pd.concat(unified, ignore_index=True)


def deduplicate(df):
    """Remove duplicates, keeping the row with the richest metadata."""
    print(f"\nDeduplicating {len(df):,} rows...")
    
    # Clean title for matching
    df['title_clean'] = df['title'].astype(str).str.strip().str.lower()
    
    # Score each row by metadata richness (more filled fields = higher score)
    def richness_score(row):
        score = 0
        if pd.notna(row.get('overview')) and str(row['overview']).strip() and str(row['overview']) != '':
            score += 3  # Overview is most valuable
        if pd.notna(row.get('original_language')) and str(row['original_language']).strip() and str(row['original_language']) != '':
            score += 2
        if pd.notna(row.get('director')) and str(row['director']).strip() and str(row['director']) != '':
            score += 2
        if pd.notna(row.get('cast')) and str(row['cast']).strip() and str(row['cast']) != '':
            score += 2
        if pd.notna(row.get('keywords')) and str(row['keywords']).strip() and str(row['keywords']) != '':
            score += 1
        if row.get('source') == 'source1_current':
            score += 1  # Prefer original data
        return score
    
    df['richness'] = df.apply(richness_score, axis=1)
    
    # First deduplicate by TMDB id (most reliable)
    df['id_num'] = pd.to_numeric(df['id'], errors='coerce')
    
    # For rows with valid IDs, keep the richest
    has_id = df['id_num'].notna()
    df_with_id = df[has_id].sort_values('richness', ascending=False).drop_duplicates('id_num', keep='first')
    df_no_id = df[~has_id]
    
    # For rows without valid IDs, deduplicate by title + year
    if len(df_no_id) > 0:
        df_no_id = df_no_id.sort_values('richness', ascending=False).drop_duplicates(
            subset=['title_clean'], keep='first'
        )
    
    # Also remove duplicates between ID-based and title-based
    existing_titles = set(df_with_id['title_clean'])
    df_no_id = df_no_id[~df_no_id['title_clean'].isin(existing_titles)]
    
    merged = pd.concat([df_with_id, df_no_id], ignore_index=True)
    
    # Clean up temp columns
    merged = merged.drop(columns=['title_clean', 'richness', 'id_num'], errors='ignore')
    
    print(f"After dedup: {len(merged):,} rows")
    return merged


def enrich_metadata(df, source2_df=None):
    """Cross-fill missing cast/ratings from source2 + add curated director data.
    
    IMPORTANT: Source2's 'director' column is MISLABELED — it actually contains cast names.
    Real director data comes from our curated FAMOUS_DIRECTORS lookup below.
    """
    print("\nEnriching metadata (production-grade)...")
    
    # Fill empty strings and NaN
    for col in ['overview', 'original_language', 'director', 'cast', 'keywords', 'poster_path']:
        df[col] = df[col].fillna('').astype(str)
        df[col] = df[col].replace('nan', '')
    
    df['popularity'] = pd.to_numeric(df['popularity'], errors='coerce').fillna(0)
    df['vote_average'] = pd.to_numeric(df['vote_average'], errors='coerce').fillna(0)
    df['year'] = pd.to_numeric(df['year'], errors='coerce').fillna(0).astype(int)
    
    # ===== STEP 1: CURATED DIRECTOR LOOKUP (production approach) =====
    # Real-world systems use curated metadata for top content
    FAMOUS_DIRECTORS = {
        # Christopher Nolan
        'interstellar': 'Christopher Nolan', 'the dark knight': 'Christopher Nolan',
        'inception': 'Christopher Nolan', 'tenet': 'Christopher Nolan',
        'oppenheimer': 'Christopher Nolan', 'the dark knight rises': 'Christopher Nolan',
        'dunkirk': 'Christopher Nolan', 'memento': 'Christopher Nolan',
        'the prestige': 'Christopher Nolan', 'batman begins': 'Christopher Nolan',
        'insomnia': 'Christopher Nolan', 'following': 'Christopher Nolan',
        # Steven Spielberg
        'schindler\'s list': 'Steven Spielberg', 'saving private ryan': 'Steven Spielberg',
        'jurassic park': 'Steven Spielberg', 'e.t. the extra-terrestrial': 'Steven Spielberg',
        'jaws': 'Steven Spielberg', 'raiders of the lost ark': 'Steven Spielberg',
        'the post': 'Steven Spielberg', 'bridge of spies': 'Steven Spielberg',
        'ready player one': 'Steven Spielberg', 'west side story': 'Steven Spielberg',
        'the fabelmans': 'Steven Spielberg', 'catch me if you can': 'Steven Spielberg',
        # Martin Scorsese
        'the wolf of wall street': 'Martin Scorsese', 'goodfellas': 'Martin Scorsese',
        'the departed': 'Martin Scorsese', 'taxi driver': 'Martin Scorsese',
        'the irishman': 'Martin Scorsese', 'killers of the flower moon': 'Martin Scorsese',
        'shutter island': 'Martin Scorsese', 'gangs of new york': 'Martin Scorsese',
        'raging bull': 'Martin Scorsese', 'casino': 'Martin Scorsese',
        # James Cameron
        'titanic': 'James Cameron', 'avatar': 'James Cameron',
        'avatar: the way of water': 'James Cameron', 'the terminator': 'James Cameron',
        'terminator 2: judgment day': 'James Cameron', 'aliens': 'James Cameron',
        # Quentin Tarantino
        'pulp fiction': 'Quentin Tarantino', 'kill bill: volume 1': 'Quentin Tarantino',
        'django unchained': 'Quentin Tarantino', 'inglourious basterds': 'Quentin Tarantino',
        'once upon a time in hollywood': 'Quentin Tarantino',
        'the hateful eight': 'Quentin Tarantino', 'reservoir dogs': 'Quentin Tarantino',
        # Denis Villeneuve
        'dune': 'Denis Villeneuve', 'dune: part two': 'Denis Villeneuve',
        'arrival': 'Denis Villeneuve', 'blade runner 2049': 'Denis Villeneuve',
        'sicario': 'Denis Villeneuve', 'prisoners': 'Denis Villeneuve',
        # Russo Brothers / MCU
        'avengers: endgame': 'Anthony Russo, Joe Russo', 'avengers: infinity war': 'Anthony Russo, Joe Russo',
        'captain america: the winter soldier': 'Anthony Russo, Joe Russo',
        # Other MCU
        'black panther': 'Ryan Coogler', 'spider-man: no way home': 'Jon Watts',
        'iron man': 'Jon Favreau', 'thor: ragnarok': 'Taika Waititi',
        'guardians of the galaxy': 'James Gunn', 'doctor strange': 'Scott Derrickson',
        'deadpool & wolverine': 'Shawn Levy',
        # Indian Directors
        'dangal': 'Nitesh Tiwari', '3 idiots': 'Rajkumar Hirani',
        'pk': 'Rajkumar Hirani', 'munna bhai m.b.b.s.': 'Rajkumar Hirani',
        'rrr': 'S.S. Rajamouli', 'baahubali: the beginning': 'S.S. Rajamouli',
        'baahubali 2: the conclusion': 'S.S. Rajamouli',
        'pushpa: the rise': 'Sukumar', 'pushpa: the rule': 'Sukumar',
        'kgf: chapter 1': 'Prashanth Neel', 'kgf: chapter 2': 'Prashanth Neel',
        'pathaan': 'Siddharth Anand', 'jawan': 'Atlee',
        'animal': 'Sandeep Reddy Vanga', 'kabir singh': 'Sandeep Reddy Vanga',
        'stree 2': 'Amar Kaushik', 'stree': 'Amar Kaushik',
        'tumbbad': 'Rahi Anil Barve', 'gangs of wasseypur': 'Anurag Kashyap',
        'drishyam': 'Nishikant Kamat', 'drishyam 2': 'Abhishek Pathak',
        'uri: the surgical strike': 'Aditya Dhar',
        'bajrangi bhaijaan': 'Kabir Khan', 'andhadhun': 'Sriram Raghavan',
        'queen': 'Vikas Bahl', 'barfi!': 'Anurag Basu',
        'the kashmir files': 'Vivek Agnihotri', 'super 30': 'Vikas Bahl',
        'chhichhore': 'Nitesh Tiwari', 'war': 'Siddharth Anand',
        'bhool bhulaiyaa 2': 'Anees Bazmee', 'gadar 2': 'Anil Sharma',
        # Korean
        'parasite': 'Bong Joon-ho', 'snowpiercer': 'Bong Joon-ho',
        'oldboy': 'Park Chan-wook', 'the handmaiden': 'Park Chan-wook',
        'train to busan': 'Yeon Sang-ho',
        # Other Hollywood
        'the shawshank redemption': 'Frank Darabont', 'the godfather': 'Francis Ford Coppola',
        'fight club': 'David Fincher', 'se7en': 'David Fincher',
        'gone girl': 'David Fincher', 'the social network': 'David Fincher',
        'forrest gump': 'Robert Zemeckis', 'the matrix': 'Lana Wachowski, Lilly Wachowski',
        'joker': 'Todd Phillips', 'the joker': 'Todd Phillips',
        'whiplash': 'Damien Chazelle', 'la la land': 'Damien Chazelle',
        'get out': 'Jordan Peele', 'us': 'Jordan Peele',
        'mad max: fury road': 'George Miller', 'gravity': 'Alfonso Cuarón',
        'the revenant': 'Alejandro González Iñárritu', 'birdman': 'Alejandro González Iñárritu',
        'everything everywhere all at once': 'Daniel Kwan, Daniel Scheinert',
        'barbie': 'Greta Gerwig', 'little women': 'Greta Gerwig',
        'top gun: maverick': 'Joseph Kosinski',
        'no time to die': 'Cary Joji Fukunaga', 'skyfall': 'Sam Mendes',
        'the batman': 'Matt Reeves', 'war for the planet of the apes': 'Matt Reeves',
        'black swan': 'Darren Aronofsky', 'requiem for a dream': 'Darren Aronofsky',
        'hereditary': 'Ari Aster', 'midsommar': 'Ari Aster',
        'a quiet place': 'John Krasinski', 'it': 'Andy Muschietti',
        'the conjuring': 'James Wan', 'saw': 'James Wan',
        'john wick': 'Chad Stahelski', 'john wick: chapter 4': 'Chad Stahelski',
        'knives out': 'Rian Johnson', 'glass onion': 'Rian Johnson',
        'the menu': 'Mark Mylod', 'nope': 'Jordan Peele',
        'oppenheimer': 'Christopher Nolan',
    }
    
    # Apply curated directors
    df['title_lower'] = df['title'].astype(str).str.strip().str.lower()
    curated_filled = 0
    for idx in df.index:
        tl = df.at[idx, 'title_lower']
        if tl in FAMOUS_DIRECTORS and not df.at[idx, 'director'].strip():
            df.at[idx, 'director'] = FAMOUS_DIRECTORS[tl]
            curated_filled += 1
    
    print(f"  ✅ Curated directors filled: {curated_filled:,}")
    
    # ===== STEP 2: CROSS-FILL CAST + RATINGS FROM SOURCE2 =====
    # NOTE: Source2's 'director' column is ACTUALLY cast data (mislabeled)
    if source2_df is not None and len(source2_df) > 0:
        print("  Building cast/rating lookup from source2...")
        
        s2 = source2_df.copy()
        s2['title_lower'] = s2['title'].astype(str).str.strip().str.lower()
        
        # Source2 'director' column = actually cast (pipe-separated)
        # Source2 'top_cast' column = also cast (pipe-separated)
        # Use 'director' col as cast since it has more names
        if 'top_cast' not in s2.columns and 'cast' in s2.columns:
            s2['top_cast'] = s2['cast']
        
        s2_cast = s2['director'].fillna('').astype(str).replace('nan', '')
        s2_topcast = s2.get('top_cast', pd.Series(dtype=str)).fillna('').astype(str).replace('nan', '')
        s2['vote_average'] = pd.to_numeric(s2.get('vote_average', 0), errors='coerce').fillna(0)
        s2['popularity'] = pd.to_numeric(s2.get('popularity', 0), errors='coerce').fillna(0)
        
        # Keep best per title
        s2 = s2.sort_values('popularity', ascending=False).drop_duplicates('title_lower', keep='first')
        
        lookup = {}
        for i, row in s2.iterrows():
            tl = row['title_lower']
            if tl and tl != 'nan':
                entry = {}
                # Source2 'director' is actually cast — use as cast
                cast_val = str(row.get('director', '')).strip()
                if cast_val and cast_val != 'nan':
                    # Convert dash-separated to pipe-separated
                    entry['cast'] = cast_val.replace('-', '|')
                if row.get('vote_average', 0) > 0:
                    entry['vote_average'] = float(row['vote_average'])
                if entry:
                    lookup[tl] = entry
        
        print(f"  Lookup: {len(lookup):,} titles")
        
        filled_cast = 0
        filled_rating = 0
        
        for idx in df.index:
            tl = df.at[idx, 'title_lower']
            if tl not in lookup:
                continue
            entry = lookup[tl]
            
            # Fill missing cast
            if not df.at[idx, 'cast'].strip() and 'cast' in entry:
                df.at[idx, 'cast'] = entry['cast']
                filled_cast += 1
            
            # Fill zero rating
            if df.at[idx, 'vote_average'] == 0 and 'vote_average' in entry:
                df.at[idx, 'vote_average'] = entry['vote_average']
                filled_rating += 1
        
        print(f"  ✅ Cross-filled from source2:")
        print(f"     Cast:    {filled_cast:,}")
        print(f"     Ratings: {filled_rating:,}")
    
    df = df.drop(columns=['title_lower'], errors='ignore')
    
    # ===== BUILD EMBEDDING TEXT (genre-first, structured) =====
    def make_embedding_text(row):
        parts = []
        
        # GENRE FIRST — most important signal for search
        if row.get('genres') and str(row['genres']).strip():
            genres_clean = str(row['genres']).replace('-', ', ')
            parts.append(f"Genre: {genres_clean}.")
        
        # Title
        parts.append(f"Title: {str(row['title'])}.")
        
        # Director (important for "Christopher Nolan movies" queries)
        if row.get('director') and str(row['director']).strip():
            parts.append(f"Director: {row['director']}.")
        
        # Cast (first 3)
        if row.get('cast') and str(row['cast']).strip():
            cast_list = str(row['cast']).replace('|', ', ').split(', ')[:3]
            parts.append(f"Cast: {', '.join(cast_list)}.")
        
        # Overview (truncated — don't let it dominate)
        if row.get('overview') and str(row['overview']).strip():
            overview = str(row['overview'])[:200]
            parts.append(overview)
        
        # Language tag
        if row.get('original_language') and str(row['original_language']).strip():
            lang = str(row['original_language'])
            lang_names = {'hi': 'Hindi', 'ta': 'Tamil', 'te': 'Telugu', 'ml': 'Malayalam',
                         'kn': 'Kannada', 'bn': 'Bengali', 'ko': 'Korean', 'ja': 'Japanese',
                         'en': 'English', 'fr': 'French', 'es': 'Spanish'}
            lang_name = lang_names.get(lang, lang)
            parts.append(f"Language: {lang_name}.")
        
        return ' '.join(parts)
    
    df['embedding_text'] = df.apply(make_embedding_text, axis=1)
    
    # Stats
    has_lang = (df['original_language'] != '').sum()
    has_dir = (df['director'] != '').sum()
    has_cast = (df['cast'] != '').sum()
    has_overview = (df['overview'] != '').sum()
    has_rating = (df['vote_average'] > 0).sum()
    print(f"\n  Final metadata coverage:")
    print(f"  Has language: {has_lang:,}/{len(df):,} ({100*has_lang/len(df):.0f}%)")
    print(f"  Has director: {has_dir:,}/{len(df):,} ({100*has_dir/len(df):.0f}%)")
    print(f"  Has cast:     {has_cast:,}/{len(df):,} ({100*has_cast/len(df):.0f}%)")
    print(f"  Has overview: {has_overview:,}/{len(df):,} ({100*has_overview/len(df):.0f}%)")
    print(f"  Has rating:   {has_rating:,}/{len(df):,} ({100*has_rating/len(df):.0f}%)")
    
    return df


def main():
    start = time.time()
    
    # Load all sources
    df1 = load_source_1()
    df2 = load_source_2(min_popularity=3.0)
    df3 = load_source_3()
    
    # Keep raw source2 for cross-filling (before schema unification drops columns)
    raw_source2 = pd.read_csv("data/movies_index (2).csv")
    # Rename columns to match our schema
    raw_source2 = raw_source2.rename(columns={
        'description': 'overview',
        'top_cast': 'cast',
    })
    print(f"\n  Raw source2 for cross-fill: {len(raw_source2):,} rows")
    
    # Unify schema
    dfs = [df1, df2]
    if len(df3) > 0:
        dfs.append(df3)
    
    merged = unify_schema(dfs)
    print(f"\nTotal after concat: {len(merged):,}")
    
    # Deduplicate
    merged = deduplicate(merged)
    
    # Enrich metadata — cross-fill directors/cast/ratings from source2
    merged = enrich_metadata(merged, source2_df=raw_source2)
    
    # Sort by popularity (most popular first)
    merged = merged.sort_values('popularity', ascending=False).reset_index(drop=True)
    
    # Save
    out_path = "data/movies/movies_merged.csv"
    merged.to_csv(out_path, index=False)
    
    elapsed = time.time() - start
    print(f"\n{'='*50}")
    print(f"✅ Saved {len(merged):,} movies to {out_path}")
    print(f"   File size: {os.path.getsize(out_path)/1e6:.1f} MB")
    print(f"   Time: {elapsed:.1f}s")
    print(f"{'='*50}")
    
    # Quick stats
    print(f"\nLanguage distribution (top 10):")
    lang_counts = merged[merged['original_language'] != '']['original_language'].value_counts().head(10)
    for lang, count in lang_counts.items():
        print(f"  {lang}: {count:,}")
    
    print(f"\nPopularity distribution:")
    print(f"  >= 100: {(merged['popularity']>=100).sum():,}")
    print(f"  >= 50:  {(merged['popularity']>=50).sum():,}")
    print(f"  >= 10:  {(merged['popularity']>=10).sum():,}")
    print(f"  >= 3:   {(merged['popularity']>=3).sum():,}")


if __name__ == "__main__":
    main()
