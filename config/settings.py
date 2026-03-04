"""
Centralized Configuration for Entertainment Recommendation System.

All configuration settings in one place. Override via environment variables or .env file.
"""

import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    """Centralized settings for the recommendation system."""
    
    # ================================================================
    # API KEYS
    # ================================================================
    TMDB_API_KEY = os.getenv("TMDB_API_KEY", "")
    TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500"
    TMDB_API_BASE = "https://api.themoviedb.org/3"
    
    SPOTIFY_CLIENT_ID = os.getenv("SPOTIFY_ID", "")
    SPOTIFY_CLIENT_SECRET = os.getenv("SPOTIFY_SECRET", "")
    
    # ================================================================
    # PATHS
    # ================================================================
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    DATA_DIR = os.path.join(PROJECT_ROOT, "data")
    MOVIES_CSV = os.path.join(DATA_DIR, "movies", "movies.csv")
    MOVIES_EMBEDDINGS = os.path.join(DATA_DIR, "movies", "embeddings.npy")
    TV_CSV = os.path.join(DATA_DIR, "tv_shows", "tv_shows.csv")
    TV_EMBEDDINGS = os.path.join(DATA_DIR, "tv_shows", "embeddings.npy")
    SONGS_CSV = os.path.join(DATA_DIR, "songs", "songs.csv")
    SONGS_EMBEDDINGS = os.path.join(DATA_DIR, "songs", "embeddings.npy")
    
    CHROMADB_PATH = os.path.join(DATA_DIR, "chromadb")
    PROFILES_DIR = os.path.join(DATA_DIR, "profiles")
    EVAL_RESULTS_DIR = os.path.join(DATA_DIR, "eval_results")
    LOGS_DIR = os.path.join(PROJECT_ROOT, "logs")
    
    # ================================================================
    # MODEL SETTINGS
    # ================================================================
    EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
    LLM_MODEL = "phi3:mini"
    OLLAMA_BASE_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
    LLM_MAX_TOKENS = 500
    LLM_TEMPERATURE = 0.7
    
    # ================================================================
    # SEARCH SETTINGS
    # ================================================================
    DEFAULT_TOP_K = 8
    MIN_RATING = 5.0
    MAX_RESULTS = 15
    
    # ChromaDB collections
    COLLECTIONS = {
        "movies": "movies",
        "tv_shows": "tv_shows",
        "songs": "songs"
    }
    
    # ================================================================
    # RERANKER WEIGHTS
    # ================================================================
    RERANK_WEIGHT_RELEVANCE = 0.40
    RERANK_WEIGHT_PREFERENCE = 0.25
    RERANK_WEIGHT_POPULARITY = 0.10
    RERANK_WEIGHT_RECENCY = 0.10
    RERANK_WEIGHT_RATING = 0.15
    RERANK_DIVERSITY_PENALTY = 0.15
    
    # ================================================================
    # TMDB COLLECTOR SETTINGS
    # ================================================================
    TMDB_RATE_LIMIT = 35       # Requests per batch before pause
    TMDB_RATE_PAUSE = 2.0      # Seconds between batches
    TMDB_REQUEST_DELAY = 0.25  # Seconds between requests
    TMDB_TIMEOUT = 30          # Request timeout
    TMDB_MAX_RETRIES = 3
    
    INDIAN_LANGUAGES = [
        ("hi", "Hindi"), ("ta", "Tamil"), ("te", "Telugu"),
        ("ml", "Malayalam"), ("kn", "Kannada"), ("bn", "Bengali"),
        ("mr", "Marathi"), ("pa", "Punjabi"), ("gu", "Gujarati")
    ]
    
    YEAR_RANGE = (2010, 2026)
    
    # ================================================================
    # SERVER SETTINGS
    # ================================================================
    FLASK_PORT = int(os.getenv("PORT", 5000))
    FLASK_DEBUG = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    FLASK_THREADED = True
    
    # ================================================================
    # CACHE SETTINGS
    # ================================================================
    CACHE_ENABLED = True
    CACHE_MAX_SIZE = 256
    CACHE_TTL_SECONDS = 600  # 10 minutes
    
    # ================================================================
    # LOGGING
    # ================================================================
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    LOG_FILE = os.path.join(LOGS_DIR, "app.log")
    
    @classmethod
    def validate(cls):
        """Validate that required settings are configured."""
        issues = []
        
        if not cls.TMDB_API_KEY:
            issues.append("TMDB_API_KEY not set (check .env)")
        
        if not os.path.exists(cls.DATA_DIR):
            issues.append(f"Data directory not found: {cls.DATA_DIR}")
        
        return issues
    
    @classmethod
    def print_summary(cls):
        """Print configuration summary."""
        print("=" * 50)
        print("⚙️  Configuration Summary")
        print("=" * 50)
        print(f"  Project root:    {cls.PROJECT_ROOT}")
        print(f"  Data dir:        {cls.DATA_DIR}")
        print(f"  ChromaDB:        {cls.CHROMADB_PATH}")
        print(f"  Embedding model: {cls.EMBEDDING_MODEL}")
        print(f"  LLM model:       {cls.LLM_MODEL}")
        print(f"  Ollama URL:      {cls.OLLAMA_BASE_URL}")
        print(f"  Flask port:      {cls.FLASK_PORT}")
        print(f"  Cache enabled:   {cls.CACHE_ENABLED}")
        print(f"  Log level:       {cls.LOG_LEVEL}")
        
        issues = cls.validate()
        if issues:
            print(f"\n  ⚠️  Issues:")
            for issue in issues:
                print(f"    - {issue}")
        else:
            print(f"\n  ✅ All settings valid")
        print("=" * 50)


# Global settings instance
settings = Settings()


if __name__ == "__main__":
    settings.print_summary()
