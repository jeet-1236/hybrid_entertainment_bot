"""
Hybrid Entertainment Chatbot
Netflix-style web dashboard for movie, TV show, and music recommendations.
"""

import os
import sys
import base64
import time
import logging
import hashlib
from functools import lru_cache
from collections import OrderedDict
from flask import Flask, render_template_string, jsonify, request
import requests

# Load environment variables from .env file
from dotenv import load_dotenv
load_dotenv()

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ========== STRUCTURED LOGGING ==========
LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")
os.makedirs(LOG_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(LOG_DIR, "app.log")),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("entertainment_hub")


# ========== LRU SEARCH CACHE ==========
class SearchCache:
    """Time-bounded LRU cache for search results."""
    
    def __init__(self, max_size: int = 256, ttl_seconds: int = 600):
        self.max_size = max_size
        self.ttl = ttl_seconds
        self._cache: OrderedDict = OrderedDict()
    
    def _make_key(self, query: str, **kwargs) -> str:
        raw = f"{query.lower().strip()}|{sorted(kwargs.items())}"
        return hashlib.md5(raw.encode()).hexdigest()
    
    def get(self, query: str, **kwargs):
        key = self._make_key(query, **kwargs)
        if key in self._cache:
            entry = self._cache[key]
            if time.time() - entry["time"] < self.ttl:
                self._cache.move_to_end(key)
                logger.debug(f"Cache HIT: {query[:50]}")
                return entry["data"]
            else:
                del self._cache[key]
        return None
    
    def put(self, query: str, data, **kwargs):
        key = self._make_key(query, **kwargs)
        self._cache[key] = {"data": data, "time": time.time()}
        self._cache.move_to_end(key)
        
        while len(self._cache) > self.max_size:
            self._cache.popitem(last=False)
    
    @property
    def size(self):
        return len(self._cache)

search_cache = SearchCache()

# API Keys
TMDB_API_KEY = os.getenv("TMDB_API_KEY", "3a3eb09cbd1f37a096def3cf14c936da")
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500"
SPOTIFY_ID = os.getenv("SPOTIFY_ID", "1fa36c0e1d254011b936c360a05f8dd1")
SPOTIFY_SECRET = os.getenv("SPOTIFY_SECRET", "90edad9438b94ac29989bcc62e3b5b76")

# Spotify token cache
_spotify_token = None
_spotify_token_expires = 0

app = Flask(__name__)

# Custom JSON encoder to handle numpy types (works with Flask 2.x+)
import json
import numpy as np
import math
from flask.json.provider import DefaultJSONProvider

def sanitize_for_json(obj):
    """Recursively replace NaN/inf with None for JSON safety."""
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [sanitize_for_json(v) for v in obj]
    elif isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if math.isnan(v) or math.isinf(v) else v
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif obj is np.nan:
        return None
    return obj

class NumpyJSONProvider(DefaultJSONProvider):
    @staticmethod
    def default(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            v = float(obj)
            return None if math.isnan(v) or math.isinf(v) else v
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.bool_):
            return bool(obj)
        raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

app.json_provider_class = NumpyJSONProvider
app.json = NumpyJSONProvider(app)

# Initialize recommenders lazily
_movie_recommender = None
_tv_recommender = None
_song_recommender = None



# Project root directory (parent of chatbot folder)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def get_movie_recommender():
    global _movie_recommender
    if _movie_recommender is None:
        from recommenders.movie_recommender import MovieRecommender
        _movie_recommender = MovieRecommender()
        # Use merged (TMDB-enriched, 68K) if available, else raw
        csv_path = os.path.join(PROJECT_ROOT, "data/movies/movies_merged.csv")
        if not os.path.exists(csv_path):
            csv_path = os.path.join(PROJECT_ROOT, "data/movies/movies.csv")
        _movie_recommender.load_data(
            csv_path,
            os.path.join(PROJECT_ROOT, "data/movies/embeddings.npy")
        )
    return _movie_recommender


def get_tv_recommender():
    global _tv_recommender
    if _tv_recommender is None:
        from recommenders.tv_recommender import TVRecommender
        _tv_recommender = TVRecommender()
        _tv_recommender.load_data(
            os.path.join(PROJECT_ROOT, "data/tv_shows/tv_shows.csv"),
            os.path.join(PROJECT_ROOT, "data/tv_shows/embeddings.npy")
        )
    return _tv_recommender


def get_song_recommender():
    global _song_recommender
    if _song_recommender is None:
        from recommenders.song_recommender import SongRecommender
        _song_recommender = SongRecommender()
        # Use merged songs if available, else old path
        csv_path = os.path.join(PROJECT_ROOT, "data/songs/songs_merged.csv")
        if not os.path.exists(csv_path):
            csv_path = os.path.join(PROJECT_ROOT, "data/music/songs.csv")
        emb_path = os.path.join(PROJECT_ROOT, "data/songs/embeddings.npy")
        if not os.path.exists(emb_path):
            emb_path = os.path.join(PROJECT_ROOT, "data/music/embeddings.npy")
        _song_recommender.load_songs(csv_path)
        _song_recommender.load_embeddings(emb_path)
    return _song_recommender


def get_poster_url(tmdb_id: int, media_type: str = "movie") -> str:
    """Fetch poster URL from TMDB API."""
    if not TMDB_API_KEY or not tmdb_id:
        return ""
    
    try:
        url = f"https://api.themoviedb.org/3/{media_type}/{tmdb_id}?api_key={TMDB_API_KEY}"
        response = requests.get(url, timeout=5)
        if response.ok:
            data = response.json()
            poster_path = data.get("poster_path")
            if poster_path:
                return f"{TMDB_IMAGE_BASE}{poster_path}"
    except:
        pass
    return ""


def get_streaming_info(tmdb_id: int, media_type: str = "movie") -> list:
    """Get streaming availability from TMDB."""
    if not TMDB_API_KEY or not tmdb_id:
        return []
    
    try:
        url = f"https://api.themoviedb.org/3/{media_type}/{tmdb_id}/watch/providers?api_key={TMDB_API_KEY}"
        response = requests.get(url, timeout=5)
        if response.ok:
            data = response.json()
            # Get US providers (or IN for India)
            providers = data.get("results", {}).get("IN", data.get("results", {}).get("US", {}))
            return providers.get("flatrate", [])[:3]  # Top 3 streaming services
    except:
        pass
    return []


def get_spotify_token():
    """Get Spotify API access token."""
    global _spotify_token, _spotify_token_expires
    import time
    
    # Return cached token if valid
    if _spotify_token and time.time() < _spotify_token_expires:
        return _spotify_token
    
    if not SPOTIFY_ID or not SPOTIFY_SECRET:
        return None
    
    try:
        auth_str = f"{SPOTIFY_ID}:{SPOTIFY_SECRET}"
        auth_b64 = base64.b64encode(auth_str.encode()).decode()
        
        response = requests.post(
            "https://accounts.spotify.com/api/token",
            headers={"Authorization": f"Basic {auth_b64}"},
            data={"grant_type": "client_credentials"},
            timeout=10
        )
        
        if response.ok:
            data = response.json()
            _spotify_token = data["access_token"]
            _spotify_token_expires = time.time() + data.get("expires_in", 3600) - 60
            return _spotify_token
    except Exception as e:
        print(f"Spotify auth error: {e}")
    return None


def get_song_artwork(title: str, artist: str) -> str:
    """Fetch song artwork from Spotify API."""
    token = get_spotify_token()
    if not token:
        return ""
    
    try:
        query = f"track:{title} artist:{artist}"
        response = requests.get(
            "https://api.spotify.com/v1/search",
            headers={"Authorization": f"Bearer {token}"},
            params={"q": query, "type": "track", "limit": 1},
            timeout=5
        )
        
        if response.ok:
            data = response.json()
            tracks = data.get("tracks", {}).get("items", [])
            if tracks and tracks[0].get("album", {}).get("images"):
                # Get medium-sized image
                images = tracks[0]["album"]["images"]
                return images[1]["url"] if len(images) > 1 else images[0]["url"]
    except Exception as e:
        print(f"Spotify search error: {e}")
    return ""


# Netflix-style HTML template
DASHBOARD_HTML = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Entertainment Hub</title>
    <link href="https://fonts.googleapis.com/css2?family=Netflix+Sans:wght@400;700&family=Bebas+Neue&display=swap" rel="stylesheet">
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: 'Segoe UI', 'Netflix Sans', Arial, sans-serif;
            background: linear-gradient(135deg, #0a0a0a 0%, #1a1a2e 50%, #0a0a0a 100%);
            min-height: 100vh;
            color: #ffffff;
        }
        
        /* Header */
        .header {
            background: linear-gradient(to bottom, rgba(0,0,0,0.9), transparent);
            padding: 20px 50px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            position: fixed;
            top: 0;
            left: 0;
            right: 0;
            z-index: 100;
        }
        
        .logo {
            font-family: 'Bebas Neue', serif;
            font-size: 2.5rem;
            background: linear-gradient(90deg, #e50914, #ff6b6b);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            letter-spacing: 3px;
        }
        
        .nav-links {
            display: flex;
            gap: 30px;
        }
        
        .nav-link {
            color: #b3b3b3;
            text-decoration: none;
            font-size: 0.95rem;
            cursor: pointer;
            transition: color 0.3s;
        }
        
        .nav-link:hover, .nav-link.active {
            color: #ffffff;
        }
        
        /* Main Hero Area */
        .hero {
            padding: 150px 50px 60px;
            text-align: center;
            background: radial-gradient(ellipse at top, rgba(229, 9, 20, 0.15), transparent 50%);
        }
        
        .hero h1 {
            font-size: 3.5rem;
            font-weight: 700;
            margin-bottom: 15px;
            text-shadow: 2px 2px 20px rgba(0,0,0,0.5);
        }
        
        .hero p {
            color: #b3b3b3;
            font-size: 1.2rem;
            margin-bottom: 40px;
        }
        
        /* Search Box */
        .search-container {
            max-width: 700px;
            margin: 0 auto;
            position: relative;
        }
        
        .search-input {
            width: 100%;
            padding: 20px 60px 20px 25px;
            font-size: 1.1rem;
            border: none;
            border-radius: 50px;
            background: rgba(255,255,255,0.1);
            backdrop-filter: blur(10px);
            color: #fff;
            border: 2px solid rgba(255,255,255,0.1);
            transition: all 0.3s;
        }
        
        .search-input:focus {
            outline: none;
            border-color: #e50914;
            background: rgba(255,255,255,0.15);
            box-shadow: 0 0 30px rgba(229, 9, 20, 0.3);
        }
        
        .search-input::placeholder {
            color: #888;
        }
        
        .search-btn {
            position: absolute;
            right: 5px;
            top: 5px;
            bottom: 5px;
            width: 50px;
            border: none;
            border-radius: 50%;
            background: linear-gradient(135deg, #e50914, #b20710);
            color: #fff;
            cursor: pointer;
            font-size: 1.2rem;
            transition: transform 0.2s;
        }
        
        .search-btn:hover {
            transform: scale(1.05);
        }
        
        /* Category Tabs */
        .category-tabs {
            display: flex;
            justify-content: center;
            gap: 20px;
            margin-top: 30px;
        }
        
        .tab {
            padding: 12px 30px;
            border-radius: 30px;
            background: rgba(255,255,255,0.1);
            border: 1px solid rgba(255,255,255,0.1);
            color: #b3b3b3;
            cursor: pointer;
            transition: all 0.3s;
            font-size: 0.95rem;
        }
        
        .tab:hover, .tab.active {
            background: rgba(229, 9, 20, 0.5);
            border-color: #e50914;
            color: #fff;
        }
        
        /* Results Grid */
        .results-section {
            padding: 40px 50px;
        }
        
        .section-title {
            font-size: 1.5rem;
            margin-bottom: 25px;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        
        .results-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
            gap: 25px;
        }
        
        /* Card Styles */
        .card {
            position: relative;
            border-radius: 10px;
            overflow: hidden;
            background: #1a1a2e;
            transition: transform 0.3s, box-shadow 0.3s;
            cursor: pointer;
        }
        
        .card:hover {
            transform: scale(1.05) translateY(-10px);
            box-shadow: 0 20px 40px rgba(0,0,0,0.5);
            z-index: 10;
        }
        
        .card-poster {
            width: 100%;
            aspect-ratio: 2/3;
            object-fit: cover;
            background: linear-gradient(135deg, #2d2d44, #1a1a2e);
        }
        
        .card-placeholder {
            width: 100%;
            aspect-ratio: 2/3;
            display: flex;
            align-items: center;
            justify-content: center;
            background: linear-gradient(135deg, #2d2d44, #1a1a2e);
            font-size: 3rem;
        }
        
        .card-info {
            padding: 15px;
        }
        
        .card-title {
            font-weight: 600;
            font-size: 0.95rem;
            margin-bottom: 5px;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        
        .card-meta {
            color: #888;
            font-size: 0.85rem;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        
        .card-rating {
            color: #ffc107;
            display: flex;
            align-items: center;
            gap: 3px;
        }
        
        .card-genre {
            color: #e50914;
            font-size: 0.75rem;
        }
        
        .match-score {
            position: absolute;
            top: 10px;
            right: 10px;
            background: rgba(0,0,0,0.7);
            color: #00ff88;
            padding: 5px 10px;
            border-radius: 5px;
            font-size: 0.8rem;
            font-weight: 600;
        }
        
        /* Music Card - Different style */
        .card.music .card-placeholder {
            aspect-ratio: 1;
            font-size: 4rem;
            background: linear-gradient(135deg, #1db954, #191414);
        }
        
        /* Floating particles animation */
        .particles {
            position: fixed;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            pointer-events: none;
            z-index: -1;
            overflow: hidden;
        }
        
        .particle {
            position: absolute;
            width: 4px;
            height: 4px;
            background: rgba(229, 9, 20, 0.3);
            border-radius: 50%;
            animation: float 15s infinite;
        }
        
        @keyframes float {
            0%, 100% { transform: translateY(100vh) rotate(0deg); opacity: 0; }
            10% { opacity: 1; }
            90% { opacity: 1; }
            100% { transform: translateY(-100vh) rotate(720deg); opacity: 0; }
        }
        
        /* Loading animation */
        .loading {
            display: none;
            text-align: center;
            padding: 40px;
        }
        
        .spinner {
            width: 50px;
            height: 50px;
            border: 4px solid rgba(255,255,255,0.1);
            border-top-color: #e50914;
            border-radius: 50%;
            animation: spin 1s linear infinite;
            margin: 0 auto 15px;
        }
        
        @keyframes spin {
            to { transform: rotate(360deg); }
        }
        
        /* Mood buttons */
        .mood-section {
            padding: 20px 50px;
            display: flex;
            gap: 15px;
            flex-wrap: wrap;
            justify-content: center;
        }
        
        .mood-btn {
            padding: 10px 20px;
            border-radius: 20px;
            border: 1px solid rgba(255,255,255,0.2);
            background: transparent;
            color: #fff;
            cursor: pointer;
            transition: all 0.3s;
            font-size: 0.9rem;
        }
        
        .mood-btn:hover {
            background: rgba(229, 9, 20, 0.3);
            border-color: #e50914;
        }
        
        /* Responsive */
        @media (max-width: 768px) {
            .header { padding: 15px 20px; }
            .hero { padding: 120px 20px 40px; }
            .hero h1 { font-size: 2rem; }
            .results-section { padding: 20px; }
            .results-grid { grid-template-columns: repeat(2, 1fr); gap: 15px; }
            .modal-content { width: 95%; max-height: 90vh; }
        }
        
        /* Modal Styles */
        .modal-overlay {
            display: none;
            position: fixed;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background: rgba(0, 0, 0, 0.9);
            z-index: 1000;
            justify-content: center;
            align-items: center;
            backdrop-filter: blur(5px);
        }
        
        .modal-overlay.active {
            display: flex;
        }
        
        .modal-content {
            background: linear-gradient(135deg, #1a1a2e, #0a0a0a);
            border-radius: 20px;
            width: 80%;
            max-width: 900px;
            max-height: 85vh;
            overflow-y: auto;
            position: relative;
            border: 1px solid rgba(255,255,255,0.1);
            box-shadow: 0 20px 60px rgba(0,0,0,0.8);
        }
        
        .modal-close {
            position: absolute;
            top: 15px;
            right: 20px;
            font-size: 2rem;
            color: #fff;
            cursor: pointer;
            z-index: 10;
            background: rgba(0,0,0,0.5);
            border-radius: 50%;
            width: 40px;
            height: 40px;
            display: flex;
            align-items: center;
            justify-content: center;
            transition: transform 0.2s;
        }
        
        .modal-close:hover {
            transform: scale(1.1);
        }
        
        .modal-poster {
            width: 100%;
            height: 350px;
            object-fit: cover;
            border-radius: 20px 20px 0 0;
        }
        
        .modal-poster-placeholder {
            width: 100%;
            height: 250px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 5rem;
            background: linear-gradient(135deg, #2d2d44, #1a1a2e);
            border-radius: 20px 20px 0 0;
        }
        
        .modal-info {
            padding: 30px;
        }
        
        .modal-title {
            font-size: 2rem;
            font-weight: 700;
            margin-bottom: 10px;
        }
        
        .modal-meta {
            display: flex;
            gap: 15px;
            margin-bottom: 20px;
            color: #aaa;
            flex-wrap: wrap;
            align-items: center;
        }
        
        .modal-rating {
            color: #ffc107;
            font-weight: 600;
        }
        
        .modal-genre-tag {
            background: rgba(229, 9, 20, 0.3);
            padding: 5px 12px;
            border-radius: 15px;
            font-size: 0.85rem;
            color: #e50914;
        }
        
        .modal-overview {
            color: #ccc;
            line-height: 1.7;
            margin-bottom: 25px;
        }
        
        /* Streaming Providers */
        .streaming-section {
            margin-bottom: 25px;
        }
        
        .streaming-section h4 {
            color: #888;
            margin-bottom: 12px;
            font-weight: 500;
        }
        
        .streaming-providers {
            display: flex;
            gap: 12px;
            flex-wrap: wrap;
        }
        
        .provider-logo {
            width: 50px;
            height: 50px;
            border-radius: 10px;
            object-fit: cover;
            transition: transform 0.2s;
            cursor: pointer;
        }
        
        .provider-logo:hover {
            transform: scale(1.1);
        }
        
        .provider-name {
            background: rgba(255,255,255,0.1);
            padding: 8px 15px;
            border-radius: 8px;
            font-size: 0.85rem;
            display: flex;
            align-items: center;
            gap: 8px;
        }
        
        /* Action Buttons */
        .modal-actions {
            display: flex;
            gap: 15px;
            flex-wrap: wrap;
        }
        
        .action-btn {
            padding: 12px 25px;
            border-radius: 30px;
            border: none;
            font-size: 1rem;
            font-weight: 600;
            cursor: pointer;
            display: flex;
            align-items: center;
            gap: 8px;
            transition: all 0.3s;
        }
        
        .action-btn.primary {
            background: linear-gradient(135deg, #e50914, #b20710);
            color: #fff;
        }
        
        .action-btn.primary:hover {
            transform: scale(1.05);
            box-shadow: 0 5px 20px rgba(229, 9, 20, 0.4);
        }
        
        .action-btn.secondary {
            background: rgba(255,255,255,0.1);
            color: #fff;
            border: 1px solid rgba(255,255,255,0.2);
        }
        
        .action-btn.secondary:hover {
            background: rgba(255,255,255,0.2);
        }
        
        /* Trailer Modal */
        .trailer-container {
            margin-top: 20px;
            border-radius: 10px;
            overflow: hidden;
            display: none;
        }
        
        .trailer-container.active {
            display: block;
        }
        
        .trailer-container iframe {
            width: 100%;
            height: 400px;
            border: none;
        }
        
        /* ========== CHAT UI ========== */
        .chat-toggle {
            position: fixed;
            bottom: 30px;
            right: 30px;
            width: 65px;
            height: 65px;
            border-radius: 50%;
            background: linear-gradient(135deg, #e50914, #b20710);
            border: none;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.8rem;
            box-shadow: 0 5px 25px rgba(229, 9, 20, 0.4);
            z-index: 1000;
            transition: transform 0.3s, box-shadow 0.3s;
        }
        
        .chat-toggle:hover {
            transform: scale(1.1);
            box-shadow: 0 8px 35px rgba(229, 9, 20, 0.6);
        }
        
        .chat-panel {
            position: fixed;
            bottom: 110px;
            right: 30px;
            width: 400px;
            max-width: calc(100vw - 60px);
            height: 550px;
            max-height: calc(100vh - 150px);
            background: linear-gradient(180deg, #1a1a2e, #0d0d1a);
            border-radius: 20px;
            border: 1px solid rgba(255,255,255,0.1);
            box-shadow: 0 10px 50px rgba(0,0,0,0.5);
            display: none;
            flex-direction: column;
            z-index: 999;
            overflow: hidden;
        }
        
        .chat-panel.active {
            display: flex;
            animation: slideUp 0.3s ease-out;
        }
        
        @keyframes slideUp {
            from {
                opacity: 0;
                transform: translateY(20px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }
        
        .chat-header {
            padding: 15px 20px;
            background: rgba(229, 9, 20, 0.2);
            border-bottom: 1px solid rgba(255,255,255,0.1);
            display: flex;
            align-items: center;
            justify-content: space-between;
        }
        
        .chat-header h3 {
            margin: 0;
            font-size: 1.1rem;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        
        .chat-close {
            background: none;
            border: none;
            color: #888;
            font-size: 1.5rem;
            cursor: pointer;
            padding: 0;
            line-height: 1;
        }
        
        .chat-close:hover {
            color: #fff;
        }
        
        .chat-messages {
            flex: 1;
            overflow-y: auto;
            padding: 20px;
            display: flex;
            flex-direction: column;
            gap: 15px;
        }
        
        .chat-message {
            max-width: 85%;
            padding: 12px 16px;
            border-radius: 18px;
            line-height: 1.5;
            font-size: 0.95rem;
        }
        
        .chat-message.user {
            align-self: flex-end;
            background: linear-gradient(135deg, #e50914, #b20710);
            color: #fff;
            border-bottom-right-radius: 5px;
        }
        
        .chat-message.bot {
            align-self: flex-start;
            background: rgba(255,255,255,0.1);
            color: #eee;
            border-bottom-left-radius: 5px;
        }
        
        .chat-message.bot strong {
            color: #e50914;
        }
        
        .chat-suggestions {
            display: flex;
            gap: 8px;
            flex-wrap: wrap;
            padding: 10px 20px;
            border-top: 1px solid rgba(255,255,255,0.05);
        }
        
        .chat-suggestion {
            background: rgba(255,255,255,0.08);
            border: 1px solid rgba(255,255,255,0.1);
            color: #ccc;
            padding: 8px 14px;
            border-radius: 20px;
            font-size: 0.85rem;
            cursor: pointer;
            transition: all 0.2s;
        }
        
        .chat-suggestion:hover {
            background: rgba(229, 9, 20, 0.3);
            border-color: rgba(229, 9, 20, 0.5);
            color: #fff;
        }
        
        .chat-input-area {
            padding: 15px;
            border-top: 1px solid rgba(255,255,255,0.1);
            display: flex;
            gap: 10px;
        }
        
        .chat-input {
            flex: 1;
            padding: 12px 16px;
            border-radius: 25px;
            border: 1px solid rgba(255,255,255,0.15);
            background: rgba(255,255,255,0.05);
            color: #fff;
            font-size: 0.95rem;
            outline: none;
        }
        
        .chat-input:focus {
            border-color: #e50914;
        }
        
        .chat-input::placeholder {
            color: #666;
        }
        
        .chat-send {
            width: 45px;
            height: 45px;
            border-radius: 50%;
            background: linear-gradient(135deg, #e50914, #b20710);
            border: none;
            color: #fff;
            font-size: 1.2rem;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            transition: transform 0.2s;
        }
        
        .chat-send:hover {
            transform: scale(1.1);
        }
        
        .chat-typing {
            display: flex;
            gap: 4px;
            padding: 12px 16px;
            align-self: flex-start;
            background: rgba(255,255,255,0.1);
            border-radius: 18px;
        }
        
        .chat-typing span {
            width: 8px;
            height: 8px;
            background: #888;
            border-radius: 50%;
            animation: typing 1.4s infinite;
        }
        
        .chat-typing span:nth-child(2) { animation-delay: 0.2s; }
        .chat-typing span:nth-child(3) { animation-delay: 0.4s; }
        
        @keyframes typing {
            0%, 100% { opacity: 0.3; transform: translateY(0); }
            50% { opacity: 1; transform: translateY(-5px); }
        }
    </style>
</head>
<body>
    <div class="particles" id="particles"></div>
    
    <header class="header">
        <div class="logo">ENTERTAINMENT HUB</div>
        <nav class="nav-links">
            <span class="nav-link active" data-type="all">All</span>
            <span class="nav-link" data-type="movies">Movies</span>
            <span class="nav-link" data-type="tv">TV Shows</span>
            <span class="nav-link" data-type="music">Music</span>
        </nav>
    </header>
    
    <main>
        <section class="hero">
            <h1>What do you want to watch?</h1>
            <p>Discover movies, TV shows, and music tailored just for you</p>
            
            <div class="search-container">
                <input type="text" class="search-input" id="searchInput" 
                       placeholder="Try 'movies like Inception' or 'happy upbeat songs'...">
                <button class="search-btn" id="searchBtn">🔍</button>
            </div>
            
            <div class="category-tabs">
                <span class="tab active" data-category="all">🎯 All</span>
                <span class="tab" data-category="movies">🎬 Movies</span>
                <span class="tab" data-category="tv">📺 TV Shows</span>
                <span class="tab" data-category="music">🎵 Music</span>
            </div>
        </section>
        
        <section class="mood-section">
            <button class="mood-btn" data-mood="action">🔥 Action Packed</button>
            <button class="mood-btn" data-mood="romantic">❤️ Romantic</button>
            <button class="mood-btn" data-mood="funny">😂 Funny</button>
            <button class="mood-btn" data-mood="scary">👻 Scary</button>
            <button class="mood-btn" data-mood="sad">😢 Emotional</button>
            <button class="mood-btn" data-mood="party">🎉 Party</button>
        </section>
        
        <div class="loading" id="loading">
            <div class="spinner"></div>
            <p>Finding the best recommendations...</p>
        </div>
        
        <section class="results-section" id="resultsSection" style="display: none;">
            <h2 class="section-title">🎯 Recommended For You</h2>
            <div class="results-grid" id="resultsGrid"></div>
        </section>
    </main>
    
    <!-- Chat UI -->
    <button class="chat-toggle" id="chatToggle" onclick="toggleChat()">💬</button>
    
    <div class="chat-panel" id="chatPanel">
        <div class="chat-header">
            <h3>🤖 Entertainment Assistant</h3>
            <button class="chat-close" onclick="toggleChat()">×</button>
        </div>
        
        <div class="chat-messages" id="chatMessages">
            <div class="chat-message bot">
                Hey! 👋 I'm your entertainment buddy! Tell me what you're in the mood for - movies, TV shows, or music!
            </div>
        </div>
        
        <div class="chat-suggestions" id="chatSuggestions">
            <button class="chat-suggestion" onclick="sendSuggestion('Action movies')">🎬 Action movies</button>
            <button class="chat-suggestion" onclick="sendSuggestion('I\\'m feeling chill')">😌 Feeling chill</button>
            <button class="chat-suggestion" onclick="sendSuggestion('Indian rap songs')">🎵 Indian rap</button>
        </div>
        
        <div class="chat-input-area">
            <input type="text" class="chat-input" id="chatInput" 
                   placeholder="Ask me anything..." 
                   onkeypress="if(event.key==='Enter') sendChat()">
            <button class="chat-send" onclick="sendChat()">➤</button>
        </div>
    </div>
    
    <script>
        // Global variables
        let currentCategory = 'all';
        let chatOpen = false;
        
        console.log('Script loading...');
        
        // Create particles
        const particlesContainer = document.getElementById('particles');
        if (particlesContainer) {
            for (let i = 0; i < 30; i++) {
                const particle = document.createElement('div');
                particle.className = 'particle';
                particle.style.left = Math.random() * 100 + '%';
                particle.style.animationDelay = Math.random() * 15 + 's';
                particle.style.animationDuration = (10 + Math.random() * 10) + 's';
                particlesContainer.appendChild(particle);
            }
        }
        
        // Tab handling
        document.querySelectorAll('.tab').forEach(tab => {
            tab.addEventListener('click', () => {
                document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
                tab.classList.add('active');
                currentCategory = tab.dataset.category;
            });
        });
        
        // Mood buttons
        document.querySelectorAll('.mood-btn').forEach(btn => {
            btn.addEventListener('click', () => {
                const mood = btn.dataset.mood;
                document.getElementById('searchInput').value = mood + ' ' + currentCategory;
                search(mood);
            });
        });
        
        // Search handling
        document.getElementById('searchBtn').addEventListener('click', () => {
            alert('Search button clicked!');
            const query = document.getElementById('searchInput').value;
            if (query) search(query);
        });
        
        document.getElementById('searchInput').addEventListener('keypress', (e) => {
            if (e.key === 'Enter') {
                alert('Enter pressed!');
                const query = document.getElementById('searchInput').value;
                if (query) search(query);
            }
        });
        
        async function search(query) {
            console.log('Search called with:', query);
            
            const loading = document.getElementById('loading');
            const resultsSection = document.getElementById('resultsSection');
            const resultsGrid = document.getElementById('resultsGrid');
            
            console.log('Loading element:', loading);
            console.log('Results section:', resultsSection);
            
            loading.style.display = 'block';
            resultsSection.style.display = 'none';
            
            try {
                const response = await fetch('/api/search', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ query, category: currentCategory })
                });
                
                const data = await response.json();
                displayResults(data);
            } catch (error) {
                console.error('Search error:', error);
                resultsGrid.innerHTML = '<p style="color: #e50914;">Error fetching recommendations</p>';
            }
            
            loading.style.display = 'none';
            resultsSection.style.display = 'block';
        }
        
        function displayResults(data) {
            const grid = document.getElementById('resultsGrid');
            grid.innerHTML = '';
            
            const allResults = [
                ...(data.movies || []).map(r => ({ ...r, type: 'movie' })),
                ...(data.tv_shows || []).map(r => ({ ...r, type: 'tv' })),
                ...(data.songs || []).map(r => ({ ...r, type: 'music' }))
            ].slice(0, 20);
            
            allResults.forEach(item => {
                const card = document.createElement('div');
                card.className = 'card ' + item.type;
                card.onclick = () => openModal(item);
                
                const emoji = item.type === 'movie' ? '🎬' : 
                              item.type === 'tv' ? '📺' : '🎵';
                
                const posterHtml = item.poster_url 
                    ? `<img class="card-poster" src="${item.poster_url}" alt="${item.title}">`
                    : `<div class="card-placeholder">${emoji}</div>`;
                
                const rating = item.rating ? `<span class="card-rating">⭐ ${item.rating.toFixed(1)}</span>` : '';
                const year = item.year || '';
                const genre = item.genres ? item.genres.split('-')[0] : (item.genre || '');
                const score = item.score ? `<span class="match-score">${(item.score * 100).toFixed(0)}% Match</span>` : '';
                
                card.innerHTML = `
                    ${posterHtml}
                    ${score}
                    <div class="card-info">
                        <div class="card-title">${item.title}</div>
                        <div class="card-meta">
                            ${rating}
                            <span>${year}</span>
                        </div>
                        <div class="card-genre">${genre}</div>
                    </div>
                `;
                
                grid.appendChild(card);
            });
            
            if (allResults.length === 0) {
                grid.innerHTML = '<p style="text-align: center; color: #888;">No results found. Try a different search!</p>';
            }
        }
        
        // Modal functions
        async function openModal(item) {
            const modal = document.getElementById('modalOverlay');
            const content = document.getElementById('modalContent');
            
            const emoji = item.type === 'movie' ? '🎬' : 
                          item.type === 'tv' ? '📺' : '🎵';
            
            const posterHtml = item.poster_url 
                ? `<img class="modal-poster" src="${item.poster_url}" alt="${item.title}">`
                : `<div class="modal-poster-placeholder">${emoji}</div>`;
            
            const ratingHtml = item.rating ? `<span class="modal-rating">⭐ ${item.rating.toFixed(1)}</span>` : '';
            const year = item.year || '';
            const overview = item.overview || 'No description available.';
            const genres = item.genres ? item.genres.split('-').map(g => 
                `<span class="modal-genre-tag">${g.trim()}</span>`
            ).join('') : '';
            
            content.innerHTML = `
                <span class="modal-close" onclick="closeModal()">×</span>
                ${posterHtml}
                <div class="modal-info">
                    <h2 class="modal-title">${item.title}</h2>
                    <div class="modal-meta">
                        ${ratingHtml}
                        <span>${year}</span>
                        ${genres}
                    </div>
                    <p class="modal-overview">${overview}</p>
                    
                    <div class="streaming-section" id="streamingSection">
                        <h4>📺 Where to Watch</h4>
                        <div class="streaming-providers" id="streamingProviders">
                            <span style="color:#888;">Loading...</span>
                        </div>
                    </div>
                    
                    <div class="trailer-container" id="trailerContainer"></div>
                    
                    <div class="modal-actions">
                        <button class="action-btn primary" onclick="playTrailer('${item.type}', ${item.tmdb_id || 0})">
                            ▶ Watch Trailer
                        </button>
                        <button class="action-btn secondary" onclick="copyToClipboard('${item.title}')">
                            📋 Copy Title
                        </button>
                    </div>
                </div>
            `;
            
            modal.classList.add('active');
            document.body.style.overflow = 'hidden';
            
            // Fetch streaming providers if tmdb_id exists
            if (item.tmdb_id && item.type !== 'music') {
                fetchStreamingProviders(item.type, item.tmdb_id);
            } else {
                document.getElementById('streamingSection').style.display = 'none';
            }
        }
        
        function closeModal() {
            document.getElementById('modalOverlay').classList.remove('active');
            document.body.style.overflow = '';
            // Stop any playing trailer
            document.getElementById('trailerContainer').innerHTML = '';
            document.getElementById('trailerContainer').classList.remove('active');
        }
        
        async function fetchStreamingProviders(type, tmdbId) {
            try {
                const response = await fetch(`/api/details/${type}/${tmdbId}`);
                const data = await response.json();
                
                const container = document.getElementById('streamingProviders');
                if (data.providers && data.providers.length > 0) {
                    container.innerHTML = data.providers.map(p => `
                        <div class="provider-name">
                            ${p.logo_path ? `<img class="provider-logo" src="https://image.tmdb.org/t/p/w92${p.logo_path}" alt="${p.provider_name}">` : ''}
                            ${p.provider_name}
                        </div>
                    `).join('');
                } else {
                    container.innerHTML = '<span style="color:#888;">No streaming info available</span>';
                }
            } catch (e) {
                document.getElementById('streamingProviders').innerHTML = '<span style="color:#888;">Could not load providers</span>';
            }
        }
        
        async function playTrailer(type, tmdbId) {
            if (!tmdbId) {
                alert('No trailer available for this title');
                return;
            }
            
            try {
                const response = await fetch(`/api/trailer/${type}/${tmdbId}`);
                const data = await response.json();
                
                if (data.youtube_key) {
                    const container = document.getElementById('trailerContainer');
                    container.innerHTML = `
                        <iframe src="https://www.youtube.com/embed/${data.youtube_key}?autoplay=1" 
                                allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture" 
                                allowfullscreen></iframe>
                    `;
                    container.classList.add('active');
                } else {
                    alert('No trailer found for this title');
                }
            } catch (e) {
                alert('Could not load trailer');
            }
        }
        
        function copyToClipboard(text) {
            navigator.clipboard.writeText(text).then(() => {
                alert('Copied to clipboard: ' + text);
            });
        }
        
        // Close modal on escape key
        document.addEventListener('keydown', (e) => {
            if (e.key === 'Escape') closeModal();
        });
        
        // ========== CHAT FUNCTIONS ==========
        function toggleChat() {
            const panel = document.getElementById('chatPanel');
            chatOpen = !chatOpen;
            if (chatOpen) {
                panel.classList.add('active');
                document.getElementById('chatInput').focus();
            } else {
                panel.classList.remove('active');
            }
        }
        
        function sendSuggestion(text) {
            document.getElementById('chatInput').value = text;
            sendChat();
        }
        
        async function sendChat() {
            const input = document.getElementById('chatInput');
            const messagesDiv = document.getElementById('chatMessages');
            const message = input.value.trim();
            
            if (!message) return;
            
            // Add user message
            messagesDiv.innerHTML += `<div class="chat-message user">${escapeHtml(message)}</div>`;
            input.value = '';
            scrollChat();
            
            // Show typing indicator
            const typingId = 'typing-' + Date.now();
            messagesDiv.innerHTML += `<div class="chat-typing" id="${typingId}"><span></span><span></span><span></span></div>`;
            scrollChat();
            
            try {
                const response = await fetch('/api/chat', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({message: message})
                });
                
                const data = await response.json();
                
                // Remove typing indicator
                document.getElementById(typingId)?.remove();
                
                // Add bot message (render markdown-like formatting)
                const formattedResponse = formatBotResponse(data.response);
                messagesDiv.innerHTML += `<div class="chat-message bot">${formattedResponse}</div>`;
                scrollChat();
                
                // Update suggestions
                if (data.suggestions && data.suggestions.length > 0) {
                    updateSuggestions(data.suggestions);
                }
                
                // If there are results, show them in the main results grid too
                if (data.results && data.results.length > 0) {
                    displayResults(data.results);
                }
                
            } catch (error) {
                document.getElementById(typingId)?.remove();
                messagesDiv.innerHTML += `<div class="chat-message bot">Sorry, I had trouble processing that. Try again!</div>`;
                scrollChat();
            }
        }
        
        function formatBotResponse(text) {
            // Simple markdown-like formatting
            // Use string-based RegExp to avoid escaping issues
            const boldRegex = new RegExp('\\\\*\\\\*(.+?)\\\\*\\\\*', 'g');
            return text
                .replace(boldRegex, '<strong>$1</strong>')
                .replace(/\\n/g, '<br>');
        }
        
        function escapeHtml(text) {
            const div = document.createElement('div');
            div.textContent = text;
            return div.innerHTML;
        }
        
        function scrollChat() {
            const messagesDiv = document.getElementById('chatMessages');
            messagesDiv.scrollTop = messagesDiv.scrollHeight;
        }
        
        window.updateSuggestions = function(suggestions) {
            const suggestionsDiv = document.getElementById('chatSuggestions');
            suggestionsDiv.innerHTML = suggestions.map(s => 
                `<button class="chat-suggestion" onclick="sendSuggestion('${s.replace(/'/g, "\\'")}')">${s}</button>`
            ).join('');
        }
        
        console.log('All functions defined!');
    </script>
    
    <!-- Modal Overlay -->
    <div class="modal-overlay" id="modalOverlay" onclick="if(event.target === this) closeModal()">
        <div class="modal-content" id="modalContent"></div>
    </div>
</body>
</html>
'''


@app.route('/')
def index():
    return render_template_string(DASHBOARD_HTML)


@app.route('/api/search', methods=['POST'])
def api_search():
    data = request.json
    query = data.get('query', '')
    category = data.get('category', 'all')
    
    results = {
        'movies': [],
        'tv_shows': [],
        'songs': []
    }
    
    try:
        # Search movies
        if category in ['all', 'movies']:
            try:
                recommender = get_movie_recommender()
                movie_results = recommender.search(query, top_k=8)
                for r in movie_results:
                    r['poster_url'] = get_poster_url(r.get('tmdb_id'), 'movie') if r.get('tmdb_id') else ''
                results['movies'] = movie_results
            except Exception as e:
                print(f"Movie search error: {e}")
        
        # Search TV shows
        if category in ['all', 'tv']:
            try:
                recommender = get_tv_recommender()
                tv_results = recommender.search(query, top_k=8)
                for r in tv_results:
                    r['poster_url'] = get_poster_url(r.get('tmdb_id'), 'tv') if r.get('tmdb_id') else ''
                results['tv_shows'] = tv_results
            except Exception as e:
                print(f"TV search error: {e}")
        
        # Search songs
        if category in ['all', 'music']:
            try:
                recommender = get_song_recommender()
                song_results = recommender.search(query, top_k=8)
                # Add Spotify artwork for first few songs
                for r in song_results[:5]:  # Limit to avoid rate limits
                    if r.get('title') and r.get('artist'):
                        r['poster_url'] = get_song_artwork(r['title'], r['artist'])
                results['songs'] = song_results
            except Exception as e:
                print(f"Music search error: {e}")
    
    except Exception as e:
        print(f"Search error: {e}")
    
    return jsonify(sanitize_for_json(results))


@app.route('/api/mood/<mood_type>/<category>')
def api_mood(mood_type, category):
    """Get mood-based recommendations."""
    results = {'movies': [], 'tv_shows': [], 'songs': []}
    
    try:
        if category in ['all', 'movies']:
            recommender = get_movie_recommender()
            results['movies'] = recommender.get_mood_recommendations(mood_type, top_k=6)
        
        if category in ['all', 'music']:
            recommender = get_song_recommender()
            results['songs'] = recommender.get_mood_recommendations(mood_type, top_k=6)
    except Exception as e:
        print(f"Mood search error: {e}")
    
    return jsonify(sanitize_for_json(results))


@app.route('/api/details/<media_type>/<int:tmdb_id>')
def api_details(media_type, tmdb_id):
    """Get detailed info including streaming providers."""
    result = {'providers': [], 'cast': []}
    
    if not TMDB_API_KEY:
        return jsonify(result)
    
    try:
        # Get streaming providers
        url = f"https://api.themoviedb.org/3/{media_type}/{tmdb_id}/watch/providers?api_key={TMDB_API_KEY}"
        response = requests.get(url, timeout=5)
        if response.ok:
            data = response.json()
            # Get India providers first, then US
            providers = data.get("results", {}).get("IN", data.get("results", {}).get("US", {}))
            flatrate = providers.get("flatrate", [])
            rent = providers.get("rent", [])
            result['providers'] = flatrate[:4] + rent[:2]  # Max 6 providers
        
        # Get cast info
        credits_url = f"https://api.themoviedb.org/3/{media_type}/{tmdb_id}/credits?api_key={TMDB_API_KEY}"
        credits_response = requests.get(credits_url, timeout=5)
        if credits_response.ok:
            credits_data = credits_response.json()
            result['cast'] = credits_data.get("cast", [])[:5]
            
    except Exception as e:
        print(f"Details API error: {e}")
    
    return jsonify(result)


@app.route('/api/trailer/<media_type>/<int:tmdb_id>')
def api_trailer(media_type, tmdb_id):
    """Get YouTube trailer key."""
    result = {'youtube_key': None}
    
    if not TMDB_API_KEY:
        return jsonify(result)
    
    try:
        url = f"https://api.themoviedb.org/3/{media_type}/{tmdb_id}/videos?api_key={TMDB_API_KEY}"
        response = requests.get(url, timeout=5)
        if response.ok:
            data = response.json()
            videos = data.get("results", [])
            
            # Look for official trailer first
            for video in videos:
                if video.get("type") == "Trailer" and video.get("site") == "YouTube":
                    result['youtube_key'] = video.get("key")
                    break
            
            # Fall back to any YouTube video
            if not result['youtube_key'] and videos:
                for video in videos:
                    if video.get("site") == "YouTube":
                        result['youtube_key'] = video.get("key")
                        break
                        
    except Exception as e:
        print(f"Trailer API error: {e}")
    
    return jsonify(result)


# ========== CHAT API ==========
# Initialize conversation manager lazily
_conversation_manager = None

def get_conv_manager():
    """Get or create conversation manager."""
    global _conversation_manager
    if _conversation_manager is None:
        try:
            from chatbot.conversation_manager import ConversationManager
            _conversation_manager = ConversationManager()
        except Exception as e:
            print(f"ConversationManager init error: {e}")
            _conversation_manager = None
    return _conversation_manager


@app.route('/api/chat', methods=['POST'])
def api_chat():
    """
    Conversational chat endpoint with explainable recommendations.
    
    Request: {"message": "I want something funny to watch"}
    Response: {
        "response": "Here are some comedy picks...",
        "results": [...],
        "intent": "search",
        "suggestions": ["More comedy", "Something else"],
        "preferences": "Favorite genres: comedy | Frequent moods: happy"
    }
    """
    data = request.get_json()
    user_message = data.get('message', '')
    session_id = data.get('session_id', 'default')
    
    if not user_message:
        return jsonify({
            "response": "Please enter a message!",
            "results": [],
            "intent": "error",
            "suggestions": ["Find a movie", "I'm feeling chill", "Bollywood songs"],
            "preferences": ""
        })
    
    conv_manager = get_conv_manager()
    
    if conv_manager:
        try:
            result = conv_manager.process_message(user_message, session_id)
            return jsonify(sanitize_for_json(result))
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"Chat error: {e}")
    
    # Fallback response
    return jsonify({
        "response": f"I'll help you find entertainment! Try searching for '{user_message}' using the search bar above.",
        "results": [],
        "intent": "fallback",
        "suggestions": ["Action movies", "Chill music", "Comedy shows"],
        "preferences": ""
    })


if __name__ == '__main__':
    print("=" * 60)
    print("🎬 Entertainment Hub - Netflix-Style Dashboard")
    print("=" * 60)
    print("\nStarting server at http://localhost:5000")
    print("Press Ctrl+C to stop\n")
    
    app.run(debug=False, port=5000, threaded=True)

