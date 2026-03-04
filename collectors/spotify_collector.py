"""
Spotify Collector - Fetch songs from Spotify API.

Targets:
- Indian songs 2020-2026: 5,000
- Indian rap 2010-2020: 2,000
- Worldwide latest 2022-2026: 3,000
"""

import requests
import pandas as pd
import time
import os
import base64
from dotenv import load_dotenv
from typing import List, Dict, Any

load_dotenv()

SPOTIFY_CLIENT_ID = os.getenv("SPOTIFY_ID")
SPOTIFY_CLIENT_SECRET = os.getenv("SPOTIFY_SECRET")


class SpotifyCollector:
    """Collect songs from Spotify API."""
    
    def __init__(self, client_id: str = None, client_secret: str = None):
        self.client_id = client_id or SPOTIFY_CLIENT_ID
        self.client_secret = client_secret or SPOTIFY_CLIENT_SECRET
        
        if not self.client_id or not self.client_secret:
            raise ValueError("Spotify credentials not found in environment (SPOTIFY_ID, SPOTIFY_SECRET)")
        
        self.token = None
        self.session = requests.Session()
        self._get_token()
    
    def _get_token(self):
        """Get access token from Spotify."""
        auth_string = f"{self.client_id}:{self.client_secret}"
        auth_bytes = auth_string.encode("utf-8")
        auth_base64 = base64.b64encode(auth_bytes).decode("utf-8")
        
        response = self.session.post(
            "https://accounts.spotify.com/api/token",
            headers={"Authorization": f"Basic {auth_base64}"},
            data={"grant_type": "client_credentials"},
            timeout=10
        )
        response.raise_for_status()
        self.token = response.json()["access_token"]
        print("✓ Spotify token obtained")
    
    def _make_request(self, endpoint: str, params: Dict = None) -> Dict:
        """Make API request."""
        if params is None:
            params = {}
        
        url = f"https://api.spotify.com/v1/{endpoint}"
        headers = {"Authorization": f"Bearer {self.token}"}
        
        try:
            response = self.session.get(url, headers=headers, params=params, timeout=10)
            if response.status_code == 401:  # Token expired
                self._get_token()
                headers = {"Authorization": f"Bearer {self.token}"}
                response = self.session.get(url, headers=headers, params=params, timeout=10)
            
            response.raise_for_status()
            time.sleep(0.1)  # Rate limiting
            return response.json()
        except Exception as e:
            print(f"API error: {e}")
            return {}
    
    def search_tracks(
        self,
        query: str,
        limit: int = 50,
        offset: int = 0,
        market: str = "IN"
    ) -> List[Dict]:
        """Search for tracks."""
        data = self._make_request("search", {
            "q": query,
            "type": "track",
            "limit": limit,
            "offset": offset,
            "market": market
        })
        
        tracks = []
        for item in data.get("tracks", {}).get("items", []):
            tracks.append(self._parse_track(item))
        
        return tracks
    
    def get_playlist_tracks(self, playlist_id: str, limit: int = 100) -> List[Dict]:
        """Get tracks from a playlist."""
        tracks = []
        offset = 0
        
        while offset < limit:
            data = self._make_request(f"playlists/{playlist_id}/tracks", {
                "limit": min(100, limit - offset),
                "offset": offset
            })
            
            items = data.get("items", [])
            if not items:
                break
            
            for item in items:
                track = item.get("track")
                if track:
                    tracks.append(self._parse_track(track))
            
            offset += len(items)
        
        return tracks
    
    def get_artist_top_tracks(self, artist_id: str, market: str = "IN") -> List[Dict]:
        """Get artist's top tracks."""
        data = self._make_request(f"artists/{artist_id}/top-tracks", {"market": market})
        
        tracks = []
        for item in data.get("tracks", []):
            tracks.append(self._parse_track(item))
        
        return tracks
    
    def search_artists(self, query: str, limit: int = 20) -> List[Dict]:
        """Search for artists."""
        data = self._make_request("search", {
            "q": query,
            "type": "artist",
            "limit": limit
        })
        
        artists = []
        for item in data.get("artists", {}).get("items", []):
            artists.append({
                "id": item.get("id"),
                "name": item.get("name"),
                "popularity": item.get("popularity"),
                "followers": item.get("followers", {}).get("total", 0),
                "genres": item.get("genres", [])
            })
        
        return artists
    
    def get_audio_features(self, track_ids: List[str]) -> Dict[str, Dict]:
        """Get audio features for tracks (batch)."""
        features = {}
        
        # Process in batches of 100
        for i in range(0, len(track_ids), 100):
            batch = track_ids[i:i+100]
            data = self._make_request("audio-features", {"ids": ",".join(batch)})
            
            for feat in data.get("audio_features", []):
                if feat:
                    features[feat["id"]] = {
                        "danceability": feat.get("danceability"),
                        "energy": feat.get("energy"),
                        "valence": feat.get("valence"),
                        "tempo": feat.get("tempo"),
                        "acousticness": feat.get("acousticness"),
                        "instrumentalness": feat.get("instrumentalness")
                    }
        
        return features
    
    def _parse_track(self, track: Dict) -> Dict:
        """Parse track data."""
        release_date = track.get("album", {}).get("release_date", "")
        year = 0
        if release_date:
            try:
                year = int(release_date[:4])
            except:
                pass
        
        return {
            "id": track.get("id"),
            "track_name": track.get("name"),
            "artist_name": ", ".join([a.get("name", "") for a in track.get("artists", [])]),
            "artist_id": track.get("artists", [{}])[0].get("id") if track.get("artists") else None,
            "album_name": track.get("album", {}).get("name"),
            "release_date": release_date,
            "year": year,
            "popularity": track.get("popularity"),
            "duration_ms": track.get("duration_ms"),
            "explicit": track.get("explicit"),
            "preview_url": track.get("preview_url"),
            "image_url": track.get("album", {}).get("images", [{}])[0].get("url") if track.get("album", {}).get("images") else None
        }
    
    def collect_indian_songs(self, target: int = 5000) -> List[Dict]:
        """Collect Indian songs from various sources."""
        all_tracks = []
        seen_ids = set()
        
        # Indian music search queries
        indian_queries = [
            # Bollywood
            "bollywood 2024", "bollywood 2023", "bollywood 2022", "bollywood 2021", "bollywood 2020",
            "hindi songs 2024", "hindi songs 2023", "hindi hit songs",
            "arijit singh", "shreya ghoshal", "neha kakkar", "badshah", "honey singh",
            "pritam", "a.r. rahman", "vishal shekhar", "amit trivedi",
            # Indian Rap
            "indian hip hop", "desi hip hop", "indian rap",
            "emiway bantai", "divine", "raftaar", "karma", "krsna", "seedhe maut",
            "mc stan", "prabh deep", "brodha v", "ikka",
            # Regional
            "punjabi songs 2024", "punjabi hits", "diljit dosanjh", "ap dhillon", "sidhu moose wala",
            "tamil songs 2024", "anirudh", "vijay antony",
            "telugu songs 2024",
            # Genres
            "indie indian", "indian pop", "bollywood romantic", "bollywood party",
            "indian lofi", "bollywood sad songs"
        ]
        
        print("Collecting Indian songs...")
        
        for query in indian_queries:
            if len(all_tracks) >= target:
                break
            
            print(f"  Searching: {query}")
            
            for offset in range(0, 500, 50):  # Max 500 per query
                if len(all_tracks) >= target:
                    break
                
                tracks = self.search_tracks(query, limit=50, offset=offset, market="IN")
                
                if not tracks:
                    break
                
                for track in tracks:
                    if track['id'] not in seen_ids:
                        seen_ids.add(track['id'])
                        track['source'] = 'indian'
                        track['genre'] = self._guess_genre(query)
                        all_tracks.append(track)
        
        print(f"  Total Indian songs: {len(all_tracks)}")
        return all_tracks[:target]
    
    def collect_worldwide_songs(self, target: int = 3000) -> List[Dict]:
        """Collect worldwide popular songs."""
        all_tracks = []
        seen_ids = set()
        
        # Global playlists and queries
        global_queries = [
            "today's top hits 2024", "global hits 2024", "top 50 global",
            "viral hits 2024", "pop hits 2024", "hip hop 2024",
            "taylor swift", "the weeknd", "drake", "bad bunny", "dua lipa",
            "post malone", "billie eilish", "ed sheeran", "ariana grande",
            "electronic dance 2024", "rock 2024", "r&b 2024",
            "latin hits 2024", "kpop hits 2024"
        ]
        
        print("Collecting worldwide songs...")
        
        for query in global_queries:
            if len(all_tracks) >= target:
                break
            
            print(f"  Searching: {query}")
            
            for offset in range(0, 300, 50):
                if len(all_tracks) >= target:
                    break
                
                tracks = self.search_tracks(query, limit=50, offset=offset, market="US")
                
                if not tracks:
                    break
                
                for track in tracks:
                    if track['id'] not in seen_ids:
                        seen_ids.add(track['id'])
                        track['source'] = 'global'
                        track['genre'] = self._guess_genre(query)
                        all_tracks.append(track)
        
        print(f"  Total worldwide songs: {len(all_tracks)}")
        return all_tracks[:target]
    
    def _guess_genre(self, query: str) -> str:
        """Guess genre from search query."""
        query_lower = query.lower()
        
        if any(word in query_lower for word in ['rap', 'hip hop', 'emiway', 'divine', 'raftaar', 'mc stan']):
            return 'hip-hop'
        elif any(word in query_lower for word in ['bollywood', 'hindi']):
            return 'bollywood'
        elif any(word in query_lower for word in ['punjabi', 'diljit', 'ap dhillon', 'sidhu']):
            return 'punjabi'
        elif any(word in query_lower for word in ['tamil', 'telugu']):
            return 'regional-indian'
        elif any(word in query_lower for word in ['lofi', 'indie']):
            return 'indie'
        elif any(word in query_lower for word in ['electronic', 'edm']):
            return 'electronic'
        elif any(word in query_lower for word in ['pop', 'taylor', 'ariana', 'billie']):
            return 'pop'
        elif any(word in query_lower for word in ['rock']):
            return 'rock'
        elif any(word in query_lower for word in ['r&b', 'weeknd']):
            return 'r&b'
        elif any(word in query_lower for word in ['latin', 'bad bunny']):
            return 'latin'
        elif any(word in query_lower for word in ['kpop']):
            return 'kpop'
        else:
            return 'other'


def collect_all_songs():
    """Main function to collect all songs."""
    print("="*60)
    print("Spotify Song Collection")
    print("="*60)
    
    collector = SpotifyCollector()
    all_songs = []
    
    # 1. Indian songs (5k from 2020-2026 + 2k from 2010-2020)
    print("\n1. Collecting Indian songs (target: 7,000)...")
    indian = collector.collect_indian_songs(target=7000)
    all_songs.extend(indian)
    
    # 2. Worldwide songs
    print("\n2. Collecting worldwide songs (target: 3,000)...")
    worldwide = collector.collect_worldwide_songs(target=3000)
    all_songs.extend(worldwide)
    
    # Add audio features (optional, slower)
    print("\n3. Getting audio features...")
    track_ids = [s['id'] for s in all_songs if s.get('id')]
    features = collector.get_audio_features(track_ids)
    
    for song in all_songs:
        if song.get('id') in features:
            song.update(features[song['id']])
    
    # Save to CSV
    df = pd.DataFrame(all_songs)
    output_path = "data/music/new_songs.csv"
    df.to_csv(output_path, index=False)
    
    print(f"\n✓ Saved {len(all_songs)} songs to {output_path}")
    
    # Summary by genre
    print("\nSongs by genre:")
    for genre, count in df['genre'].value_counts().items():
        print(f"  {genre}: {count}")
    
    return df


if __name__ == "__main__":
    collect_all_songs()
