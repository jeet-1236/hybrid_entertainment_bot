"""
TMDB FAST Enrichment — Multi-threaded, 1-API-call-per-movie.

Optimizations vs previous version:
1. Uses TMDB ID directly (skip search) → 1 call instead of 2
2. append_to_response=credits → movie details + credits in same call
3. ThreadPoolExecutor with 4 workers → 4x throughput
4. JSON cache for resumability
5. Batch saves every 500 movies

TMDB rate limit: 40 requests per 10 seconds → ~4 req/s
With this script: 29K movies ÷ 4 req/s = ~2 hours
"""
import pandas as pd
import requests
import time
import os
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock, Semaphore
from dotenv import load_dotenv

load_dotenv()
TMDB_API_KEY = os.getenv("TMDB_API_KEY", "3a3eb09cbd1f37a096def3cf14c936da")
BASE_URL = "https://api.themoviedb.org/3"

# Rate limiter: max 4 requests per second (conservative for TMDB's 40/10s)
rate_semaphore = Semaphore(4)
rate_lock = Lock()
request_times = []


def rate_limited_request(url, params, timeout=10):
    """Make a rate-limited request to TMDB API."""
    global request_times
    
    with rate_lock:
        now = time.time()
        # Remove requests older than 10 seconds
        request_times = [t for t in request_times if now - t < 10]
        
        # Wait if we've hit 38 requests in last 10 seconds
        while len(request_times) >= 38:
            sleep_time = 10 - (now - request_times[0]) + 0.1
            if sleep_time > 0:
                time.sleep(sleep_time)
            now = time.time()
            request_times = [t for t in request_times if now - t < 10]
        
        request_times.append(now)
    
    try:
        r = requests.get(url, params=params, timeout=timeout)
        return r
    except Exception as e:
        return None


def fetch_movie_credits(tmdb_id):
    """Fetch director + cast for a single movie using 1 API call."""
    r = rate_limited_request(
        f"{BASE_URL}/movie/{tmdb_id}",
        params={
            'api_key': TMDB_API_KEY,
            'append_to_response': 'credits',
            'language': 'en-US'
        }
    )
    
    if r and r.status_code == 200:
        data = r.json()
        credits = data.get('credits', {})
        
        # Director from crew
        directors = [c['name'] for c in credits.get('crew', []) if c.get('job') == 'Director']
        director = ', '.join(directors[:3]) if directors else ''
        
        # Top 5 cast
        cast_list = [c['name'] for c in credits.get('cast', [])[:5]]
        cast = '|'.join(cast_list) if cast_list else ''
        
        return {'director': director, 'cast': cast, 'status': 'ok'}
    elif r and r.status_code == 404:
        return {'director': '', 'cast': '', 'status': 'not_found'}
    else:
        return {'director': '', 'cast': '', 'status': 'error'}


def enrich_all(csv_path, workers=4):
    """Enrich ALL movies with missing director/cast via TMDB API."""
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df):,} movies")
    
    df['director'] = df['director'].fillna('').astype(str).replace('nan', '')
    df['cast'] = df['cast'].fillna('').astype(str).replace('nan', '')
    df['popularity'] = pd.to_numeric(df['popularity'], errors='coerce').fillna(0)
    df['id'] = pd.to_numeric(df['id'], errors='coerce').fillna(0).astype(int)
    
    # Load cache
    cache_path = "data/tmdb_director_cache.json"
    cache = {}
    if os.path.exists(cache_path):
        with open(cache_path, 'r', encoding='utf-8') as f:
            cache = json.load(f)
        print(f"Loaded {len(cache):,} cached results")
    
    # Target: movies with missing director OR missing cast, with valid TMDB ID
    needs_enrichment = df[
        ((df['director'].str.strip() == '') | (df['cast'].str.strip() == '')) &
        (df['id'] > 0)
    ].sort_values('popularity', ascending=False)
    
    total = len(needs_enrichment)
    print(f"Movies needing enrichment: {total:,}")
    print(f"Workers: {workers}, Rate: ~{workers} req/s")
    print(f"Estimated time: ~{total / 3.5 / 60:.0f} minutes")
    print()
    
    filled_dir = 0
    filled_cast = 0
    errors = 0
    cached_hits = 0
    counter_lock = Lock()
    start_time = time.time()
    
    # Process in batches for progress tracking
    indices = list(needs_enrichment.index)
    
    def process_movie(idx):
        nonlocal filled_dir, filled_cast, errors, cached_hits
        
        tmdb_id = str(int(df.at[idx, 'id']))
        title = str(df.at[idx, 'title'])
        needs_dir = not df.at[idx, 'director'].strip()
        needs_cast = not df.at[idx, 'cast'].strip()
        
        # Check cache
        if tmdb_id in cache:
            result = cache[tmdb_id]
            with counter_lock:
                cached_hits += 1
        else:
            # API call
            result = fetch_movie_credits(int(tmdb_id))
            with counter_lock:
                cache[tmdb_id] = result
        
        # Apply results
        with counter_lock:
            if result['status'] == 'error':
                errors += 1
                return
            
            if needs_dir and result.get('director', '').strip():
                df.at[idx, 'director'] = result['director']
                filled_dir += 1
            
            if needs_cast and result.get('cast', '').strip():
                df.at[idx, 'cast'] = result['cast']
                filled_cast += 1
    
    # Process with ThreadPool
    batch_size = 500
    for batch_start in range(0, len(indices), batch_size):
        batch = indices[batch_start:batch_start + batch_size]
        
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(process_movie, idx): idx for idx in batch}
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as e:
                    errors += 1
        
        # Progress
        done = min(batch_start + batch_size, len(indices))
        elapsed = time.time() - start_time
        rate = done / elapsed if elapsed > 0 else 0
        remaining = (len(indices) - done) / rate / 60 if rate > 0 else 0
        print(f"  [{done:,}/{total:,}] dirs={filled_dir:,} cast={filled_cast:,} "
              f"cached={cached_hits:,} errors={errors:,} "
              f"({rate:.1f}/s, ETA: {remaining:.0f}m)")
        
        # Save cache & CSV periodically
        with open(cache_path, 'w', encoding='utf-8') as f:
            json.dump(cache, f, ensure_ascii=False)
        df.to_csv(csv_path, index=False)
    
    # Final save
    with open(cache_path, 'w', encoding='utf-8') as f:
        json.dump(cache, f, ensure_ascii=False)
    df.to_csv(csv_path, index=False)
    
    elapsed = time.time() - start_time
    has_dir = (df['director'].str.strip() != '').sum()
    has_cast = (df['cast'].str.strip() != '').sum()
    
    print(f"\n{'='*55}")
    print(f"✅ TMDB ENRICHMENT COMPLETE")
    print(f"  Directors filled: {filled_dir:,}")
    print(f"  Cast filled:      {filled_cast:,}")
    print(f"  From cache:       {cached_hits:,}")
    print(f"  Errors:           {errors:,}")
    print(f"  Time:             {elapsed/60:.1f} minutes")
    print(f"  Director coverage: {has_dir:,}/{len(df):,} ({100*has_dir/len(df):.0f}%)")
    print(f"  Cast coverage:     {has_cast:,}/{len(df):,} ({100*has_cast/len(df):.0f}%)")
    print(f"{'='*55}")


if __name__ == '__main__':
    enrich_all("data/movies/movies_merged.csv", workers=4)
