"""
TMDB Collector - Fetch movies and TV shows from TMDB API.

Expanded for:
- Indian movies (Hindi, Tamil, Telugu, Malayalam, Kannada, Bengali, Marathi) 2010-2026
- Indian TV shows (all languages) 2010-2026
- Latest international movies 2022-2026
- Classic movies with high vote_count 2000-2020
- Cast & crew metadata for richer recommendations
"""

import requests
import pandas as pd
import time
import os
import json
from dotenv import load_dotenv
from typing import List, Dict, Any, Optional

load_dotenv()

TMDB_API_KEY = os.getenv("TMDB_API_KEY")
BASE_URL = "https://api.themoviedb.org/3"

# Indian language codes
INDIAN_LANGUAGES = {
    "hi": "Hindi",
    "ta": "Tamil", 
    "te": "Telugu",
    "ml": "Malayalam",
    "kn": "Kannada",
    "bn": "Bengali",
    "mr": "Marathi",
    "pa": "Punjabi",
    "gu": "Gujarati"
}


class TMDBCollector:
    """Collect movies and TV shows from TMDB API with rich metadata."""
    
    def __init__(self, api_key: str = None):
        self.api_key = api_key or TMDB_API_KEY
        if not self.api_key:
            raise ValueError("TMDB_API_KEY not found in environment")
        
        # Set up session with retries
        self.session = requests.Session()
        from urllib3.util.retry import Retry
        from requests.adapters import HTTPAdapter
        retry = Retry(total=5, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504])
        adapter = HTTPAdapter(max_retries=retry)
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)
        
        self._request_count = 0
    
    def _make_request(self, endpoint: str, params: Dict = None) -> Optional[Dict]:
        """Make API request with rate limiting and retries."""
        if params is None:
            params = {}
        params['api_key'] = self.api_key
        
        url = f"{BASE_URL}/{endpoint}"
        
        for attempt in range(3):
            try:
                response = self.session.get(url, params=params, timeout=30)
                self._request_count += 1
                
                # Rate limit: TMDB allows ~40 req/10s
                if self._request_count % 35 == 0:
                    time.sleep(2)
                else:
                    time.sleep(0.25)
                
                response.raise_for_status()
                return response.json()
            except requests.exceptions.HTTPError as e:
                if response.status_code == 429:
                    wait = 10 * (attempt + 1)
                    print(f"  ⏳ Rate limited, waiting {wait}s...")
                    time.sleep(wait)
                    continue
                print(f"  HTTP error: {e}")
                return None
            except requests.exceptions.ConnectionError as e:
                wait = 5 * (attempt + 1)
                print(f"  ⚠ Connection error (attempt {attempt+1}/3), retrying in {wait}s...")
                time.sleep(wait)
                continue
            except requests.exceptions.Timeout as e:
                wait = 10 * (attempt + 1)
                print(f"  ⚠ Timeout (attempt {attempt+1}/3), retrying in {wait}s...")
                time.sleep(wait)
                continue
            except Exception as e:
                print(f"  API error: {e}")
                return None
        
        print(f"  ❌ Failed after 3 attempts for {endpoint}")
        return None
    
    def get_movie_credits(self, movie_id: int) -> Dict:
        """Get cast and crew for a movie."""
        data = self._make_request(f"movie/{movie_id}/credits")
        if not data:
            return {"cast": "", "director": ""}
        
        # Top 5 cast members
        cast = data.get("cast", [])[:5]
        cast_names = ", ".join([c.get("name", "") for c in cast])
        
        # Director
        crew = data.get("crew", [])
        directors = [c.get("name", "") for c in crew if c.get("job") == "Director"]
        director = directors[0] if directors else ""
        
        return {"cast": cast_names, "director": director}
    
    def get_tv_credits(self, tv_id: int) -> Dict:
        """Get cast and creators for a TV show."""
        data = self._make_request(f"tv/{tv_id}/credits")
        if not data:
            return {"cast": "", "creators": ""}
        
        cast = data.get("cast", [])[:5]
        cast_names = ", ".join([c.get("name", "") for c in cast])
        
        return {"cast": cast_names}
    
    # ================================================================
    # MOVIE COLLECTION
    # ================================================================
    
    def get_movies_by_year(
        self,
        start_year: int,
        end_year: int,
        min_vote_count: int = 50,
        pages: int = 10
    ) -> List[Dict]:
        """Get movies from a year range, sorted by popularity."""
        movies = []
        
        for year in range(start_year, end_year + 1):
            print(f"  📅 {year}...", end=" ")
            year_count = 0
            
            for page in range(1, pages + 1):
                data = self._make_request("discover/movie", {
                    "primary_release_year": year,
                    "sort_by": "popularity.desc",
                    "vote_count.gte": min_vote_count,
                    "page": page,
                    "language": "en-US"
                })
                
                if not data:
                    break
                results = data.get("results", [])
                if not results:
                    break
                
                for movie in results:
                    movies.append(self._parse_movie(movie, year))
                    year_count += 1
            
            print(f"{year_count} movies")
        
        print(f"  ✓ Total: {len(movies)} movies")
        return movies
    
    def get_classic_movies(
        self,
        start_year: int = 2000,
        end_year: int = 2020,
        min_vote_count: int = 1000,
        pages: int = 5
    ) -> List[Dict]:
        """Get classic movies with high vote counts."""
        movies = []
        
        print(f"  📅 Classics {start_year}-{end_year} (votes >= {min_vote_count})...")
        
        for page in range(1, pages * 10 + 1):
            data = self._make_request("discover/movie", {
                "primary_release_date.gte": f"{start_year}-01-01",
                "primary_release_date.lte": f"{end_year}-12-31",
                "sort_by": "vote_count.desc",
                "vote_count.gte": min_vote_count,
                "page": page,
                "language": "en-US"
            })
            
            if not data:
                break
            results = data.get("results", [])
            if not results:
                break
            
            for movie in results:
                year = self._extract_year(movie.get("release_date"))
                movies.append(self._parse_movie(movie, year))
            
            if page % 10 == 0:
                print(f"    Page {page}: {len(movies)} movies...")
        
        print(f"  ✓ Total classics: {len(movies)}")
        return movies
    
    def get_indian_movies(
        self,
        start_year: int = 2010,
        end_year: int = 2026,
        pages_per_language: int = 25,
        fetch_credits: bool = True
    ) -> List[Dict]:
        """
        Get Indian movies across all major languages.
        Fetches each language separately for better coverage.
        """
        all_movies = []
        
        for lang_code, lang_name in INDIAN_LANGUAGES.items():
            print(f"\n  🎬 {lang_name} ({lang_code}) movies {start_year}-{end_year}...")
            lang_movies = []
            
            for page in range(1, pages_per_language + 1):
                data = self._make_request("discover/movie", {
                    "primary_release_date.gte": f"{start_year}-01-01",
                    "primary_release_date.lte": f"{end_year}-12-31",
                    "with_original_language": lang_code,
                    "sort_by": "popularity.desc",
                    "vote_count.gte": 5,  # Lower threshold for Indian content
                    "page": page,
                    "language": "en-US"
                })
                
                if not data:
                    break
                results = data.get("results", [])
                if not results:
                    break
                
                total_pages = data.get("total_pages", 1)
                
                for movie in results:
                    year = self._extract_year(movie.get("release_date"))
                    parsed = self._parse_movie(movie, year)
                    parsed["language"] = lang_name
                    parsed["language_code"] = lang_code
                    parsed["region"] = "India"
                    lang_movies.append(parsed)
                
                if page >= total_pages:
                    break
            
            # Fetch credits for top movies (by popularity)
            if fetch_credits and lang_movies:
                top_count = min(len(lang_movies), 100)
                print(f"    Fetching credits for top {top_count} {lang_name} movies...")
                for movie in lang_movies[:top_count]:
                    credits = self.get_movie_credits(movie["id"])
                    movie["cast"] = credits.get("cast", "")
                    movie["director"] = credits.get("director", "")
            
            print(f"    ✓ {lang_name}: {len(lang_movies)} movies")
            all_movies.extend(lang_movies)
        
        print(f"\n  ✅ Total Indian movies: {len(all_movies)}")
        return all_movies
    
    # ================================================================
    # TV SHOW COLLECTION
    # ================================================================
    
    def get_tv_shows(
        self,
        start_year: int = 2022,
        end_year: int = 2026,
        min_vote_count: int = 30,
        pages: int = 10
    ) -> List[Dict]:
        """Get TV shows from year range."""
        shows = []
        
        print(f"  📺 TV shows {start_year}-{end_year}...")
        
        for page in range(1, pages * 3 + 1):
            data = self._make_request("discover/tv", {
                "first_air_date.gte": f"{start_year}-01-01",
                "first_air_date.lte": f"{end_year}-12-31",
                "sort_by": "popularity.desc",
                "vote_count.gte": min_vote_count,
                "page": page,
                "language": "en-US"
            })
            
            if not data:
                break
            results = data.get("results", [])
            if not results:
                break
            
            for show in results:
                shows.append(self._parse_tv_show(show))
            
            if page % 10 == 0:
                print(f"    Page {page}: {len(shows)} shows...")
        
        print(f"  ✓ Total TV shows: {len(shows)}")
        return shows
    
    def get_indian_tv_shows(
        self,
        start_year: int = 2010,
        end_year: int = 2026,
        pages_per_language: int = 20,
        fetch_credits: bool = True
    ) -> List[Dict]:
        """Get Indian TV shows across all major languages."""
        all_shows = []
        
        for lang_code, lang_name in INDIAN_LANGUAGES.items():
            print(f"\n  📺 {lang_name} ({lang_code}) TV shows {start_year}-{end_year}...")
            lang_shows = []
            
            for page in range(1, pages_per_language + 1):
                data = self._make_request("discover/tv", {
                    "first_air_date.gte": f"{start_year}-01-01",
                    "first_air_date.lte": f"{end_year}-12-31",
                    "with_original_language": lang_code,
                    "sort_by": "popularity.desc",
                    "vote_count.gte": 3,  # Lower threshold for Indian TV
                    "page": page,
                    "language": "en-US"
                })
                
                if not data:
                    break
                results = data.get("results", [])
                if not results:
                    break
                
                total_pages = data.get("total_pages", 1)
                
                for show in results:
                    parsed = self._parse_tv_show(show)
                    parsed["language"] = lang_name
                    parsed["language_code"] = lang_code
                    parsed["region"] = "India"
                    lang_shows.append(parsed)
                
                if page >= total_pages:
                    break
            
            # Fetch credits for top shows
            if fetch_credits and lang_shows:
                top_count = min(len(lang_shows), 50)
                print(f"    Fetching credits for top {top_count} {lang_name} shows...")
                for show in lang_shows[:top_count]:
                    credits = self.get_tv_credits(show["id"])
                    show["cast"] = credits.get("cast", "")
            
            print(f"    ✓ {lang_name}: {len(lang_shows)} shows")
            all_shows.extend(lang_shows)
        
        print(f"\n  ✅ Total Indian TV shows: {len(all_shows)}")
        return all_shows
    
    # ================================================================
    # PARSING HELPERS
    # ================================================================
    
    def _parse_movie(self, movie: Dict, year: int = 0) -> Dict:
        """Parse a TMDB movie result into our schema."""
        if not year:
            year = self._extract_year(movie.get("release_date"))
        
        return {
            "id": movie.get("id"),
            "title": movie.get("title", ""),
            "release_year": year,
            "release_date": movie.get("release_date", ""),
            "genres": self._get_genre_names(movie.get("genre_ids", [])),
            "vote_average": movie.get("vote_average", 0),
            "vote_count": movie.get("vote_count", 0),
            "popularity": movie.get("popularity", 0),
            "overview": movie.get("overview", ""),
            "poster_path": movie.get("poster_path", ""),
            "original_language": movie.get("original_language", ""),
            "language": "",
            "language_code": movie.get("original_language", ""),
            "region": "",
            "cast": "",
            "director": ""
        }
    
    def _parse_tv_show(self, show: Dict) -> Dict:
        """Parse a TMDB TV show result into our schema."""
        year = self._extract_year(show.get("first_air_date"))
        
        return {
            "id": show.get("id"),
            "title": show.get("name", ""),
            "first_air_date": show.get("first_air_date", ""),
            "year": year,
            "genres": self._get_genre_names(show.get("genre_ids", []), is_tv=True),
            "vote_average": show.get("vote_average", 0),
            "vote_count": show.get("vote_count", 0),
            "popularity": show.get("popularity", 0),
            "overview": show.get("overview", ""),
            "poster_path": show.get("poster_path", ""),
            "original_language": show.get("original_language", ""),
            "language": "",
            "language_code": show.get("original_language", ""),
            "region": "",
            "cast": ""
        }
    
    def _extract_year(self, date_str: str) -> int:
        """Extract year from date string."""
        if date_str:
            try:
                return int(date_str[:4])
            except (ValueError, TypeError):
                pass
        return 0
    
    def _get_genre_names(self, genre_ids: List[int], is_tv: bool = False) -> str:
        """Convert genre IDs to names."""
        movie_genres = {
            28: "Action", 12: "Adventure", 16: "Animation", 35: "Comedy",
            80: "Crime", 99: "Documentary", 18: "Drama", 10751: "Family",
            14: "Fantasy", 36: "History", 27: "Horror", 10402: "Music",
            9648: "Mystery", 10749: "Romance", 878: "Science Fiction",
            10770: "TV Movie", 53: "Thriller", 10752: "War", 37: "Western"
        }
        tv_genres = {
            10759: "Action & Adventure", 16: "Animation", 35: "Comedy",
            80: "Crime", 99: "Documentary", 18: "Drama", 10751: "Family",
            10762: "Kids", 9648: "Mystery", 10763: "News", 10764: "Reality",
            10765: "Sci-Fi & Fantasy", 10766: "Soap", 10767: "Talk",
            10768: "War & Politics", 37: "Western"
        }
        
        genres = tv_genres if is_tv else movie_genres
        names = [genres.get(gid, "") for gid in genre_ids]
        return "-".join(filter(None, names))


# ================================================================
# COLLECTION FUNCTIONS
# ================================================================

def collect_all_movies():
    """Main function to collect all movies."""
    print("=" * 60)
    print("🎬 TMDB Movie Collection")
    print("=" * 60)
    
    collector = TMDBCollector()
    all_movies = []
    
    # 1. Latest movies (2022-2026)
    print("\n1. Collecting latest movies (2022-2026)...")
    latest = collector.get_movies_by_year(2022, 2026, min_vote_count=30, pages=15)
    all_movies.extend(latest)
    
    # 2. Classic movies (2000-2020 high vote count)
    print("\n2. Collecting classic movies (2000-2020, high votes)...")
    classics = collector.get_classic_movies(2000, 2020, min_vote_count=1000, pages=10)
    all_movies.extend(classics)
    
    # 3. Indian movies (ALL languages, 2010-2026)
    print("\n3. Collecting Indian movies (all languages, 2010-2026)...")
    indian = collector.get_indian_movies(2010, 2026, pages_per_language=25, fetch_credits=True)
    all_movies.extend(indian)
    
    # Remove duplicates by ID
    seen_ids = set()
    unique_movies = []
    for m in all_movies:
        if m['id'] not in seen_ids:
            seen_ids.add(m['id'])
            unique_movies.append(m)
    
    # Save to CSV
    os.makedirs("data/movies", exist_ok=True)
    df = pd.DataFrame(unique_movies)
    output_path = "data/movies/expanded_movies.csv"
    df.to_csv(output_path, index=False)
    
    print(f"\n✅ Saved {len(unique_movies)} unique movies to {output_path}")
    print(f"   Languages: {df['original_language'].value_counts().to_dict()}")
    return df


def collect_all_tv_shows():
    """Main function to collect TV shows."""
    print("\n" + "=" * 60)
    print("📺 TMDB TV Show Collection")
    print("=" * 60)
    
    collector = TMDBCollector()
    all_shows = []
    
    # 1. International TV shows
    print("\n1. Collecting international TV shows (2020-2026)...")
    intl = collector.get_tv_shows(2020, 2026, min_vote_count=20, pages=15)
    all_shows.extend(intl)
    
    # 2. Indian TV shows (ALL languages, 2010-2026)
    print("\n2. Collecting Indian TV shows (all languages, 2010-2026)...")
    indian = collector.get_indian_tv_shows(2010, 2026, pages_per_language=20, fetch_credits=True)
    all_shows.extend(indian)
    
    # Remove duplicates
    seen_ids = set()
    unique_shows = []
    for s in all_shows:
        if s['id'] not in seen_ids:
            seen_ids.add(s['id'])
            unique_shows.append(s)
    
    # Save
    os.makedirs("data/tv_shows", exist_ok=True)
    df = pd.DataFrame(unique_shows)
    output_path = "data/tv_shows/expanded_tv_shows.csv"
    df.to_csv(output_path, index=False)
    
    print(f"\n✅ Saved {len(unique_shows)} unique TV shows to {output_path}")
    print(f"   Languages: {df['original_language'].value_counts().to_dict()}")
    return df


if __name__ == "__main__":
    collect_all_movies()
    print("\n")
    collect_all_tv_shows()
