"""
Conversation Manager for entertainment chatbot.

Handles:
- Session management and routing
- Hybrid search (ChromaDB vector + metadata filtering)
- Follow-up conversations
- Explainable recommendations
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import Dict, List, Any, Optional
from chatbot.llama_client import LlamaClient, get_llama_client
from models.user_profile import UserProfile, get_user_profile
from models.reranker import ReRanker, get_reranker


class ConversationManager:
    """
    Manages conversation flow between user and recommenders.
    
    Integrates:
    - LLaMA client for NLU and explanation generation
    - ChromaDB for fast similarity search with metadata filtering
    - Follow-up handling and conversation context
    """
    
    def __init__(self):
        self.llama = get_llama_client()
        self.reranker = get_reranker()
        self.session_data: Dict[str, Any] = {}
        self.user_profiles: Dict[str, UserProfile] = {}  # session_id -> profile
        self.last_results: List[Dict] = []
        self.last_intent: str = None
        self.last_entities: Dict = {}
        
        # Try to initialize ChromaDB
        self.vector_db = None
        try:
            from database.vector_store import get_vector_db
            self.vector_db = get_vector_db("data/chromadb")
            print("✓ ConversationManager connected to ChromaDB")
        except Exception as e:
            print(f"⚠ ChromaDB not available: {e}")
        
        # Initialize sentence transformer for search
        self._model = None
    
    def _get_profile(self, session_id: str = "default") -> UserProfile:
        """Get or create user profile for session."""
        if session_id not in self.user_profiles:
            self.user_profiles[session_id] = get_user_profile(session_id)
        return self.user_profiles[session_id]
    
    def _get_model(self):
        """Lazy-load sentence transformer — must match model used for embeddings."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            # bge-small-en-v1.5: retrieval-optimized, 384-dim, fast on CPU
            self._model = SentenceTransformer('BAAI/bge-small-en-v1.5')
            print("✓ Sentence transformer loaded (bge-small-en-v1.5)")
        return self._model
    
    def process_message(self, user_message: str, session_id: str = "default") -> Dict:
        """
        Process user message and return response with explanations.
        
        Returns:
            Dict with: response, results, intent, entities, suggestions, preferences
        """
        profile = self._get_profile(session_id)
        
        # Detect intent
        intent, entities = self.llama.detect_intent(user_message)
        
        # Handle follow-up
        if intent == 'follow_up':
            return self._handle_follow_up(user_message)
        
        self.last_intent = intent
        self.last_entities = entities
        
        # Route to appropriate handler
        if intent == 'mood':
            results = self._handle_mood_search(entities)
        elif intent in ['search', 'recommend']:
            results = self._handle_search(entities)
        elif intent == 'explain':
            return self._handle_explain(entities)
        else:  # chat
            return self._handle_chat(entities)
        
        # Re-rank results using user profile + diversity
        results = self.reranker.rerank(
            results, 
            user_profile=profile, 
            entities=entities, 
            diversity=True
        )
        
        # Update user profile from this interaction
        profile.update_from_search(entities)
        
        # Store results for follow-up
        self.last_results = results
        
        # Generate response with explanations
        response_text = self.llama.generate_response(intent, entities, results)
        
        # Add to conversation history
        self.llama.add_to_history("user", user_message)
        self.llama.add_to_history("assistant", response_text)
        
        # Compute quality stats
        stats = self.reranker.compute_relevance_stats(results[:5])
        
        return {
            "response": response_text,
            "results": self._serialize_results(results[:8]),
            "intent": intent,
            "entities": entities,
            "suggestions": self._get_suggestions(intent, entities),
            "preferences": profile.get_summary(),
            "quality": stats
        }
    
    # ================================================================
    # SEARCH HANDLERS
    # ================================================================
    
    def _handle_search(self, entities: Dict) -> List[Dict]:
        """Handle search/recommend intent with production-grade hybrid approach.
        
        Pipeline: Broad retrieval (30 candidates) → Keyword/genre boost → 
                  Re-rank → Diversity → Return top-8
        """
        query = entities.get('query', '')
        media_type = entities.get('media_type', 'all')
        language = entities.get('language', '')
        year = entities.get('year', None)
        genre = entities.get('genre', '')
        
        chromadb_results = []
        recommender_results = []
        
        # ---- Source 1: ChromaDB vector search (WIDE retrieval) ----
        if self.vector_db:
            # Build search query enriched with context
            search_query = query
            if genre and genre.lower() not in query.lower():
                search_query += f" {genre}"
            if language and language.lower() not in query.lower():
                search_query += f" {language}"
            
            # Build metadata filters
            where_filter = self._build_filters(language, year, genre)
            
            # Fetch wide pool (top-30) for re-ranking
            chromadb_results = self._search_chromadb(search_query, media_type, where_filter, top_k=30)
        
        # ---- Source 2: File-based recommenders (always try) ----
        recommender_results = self._recommender_fallback(query, media_type)
        
        # ---- Merge & deduplicate ----
        results = self._merge_results(chromadb_results, recommender_results)
        
        # ---- Post-filter boost: prioritize language matches ----
        if language:
            results = self._boost_language_matches(results, language)
        
        # ---- RE-RANK with keyword/genre boost (production-grade) ----
        from models.reranker import get_reranker
        reranker = get_reranker()
        results = reranker.rerank(results, user_profile=self.user_profile, entities=entities)
        
        # Return top-8 after re-ranking
        return results[:8]
    
    def _merge_results(self, source1: List[Dict], source2: List[Dict]) -> List[Dict]:
        """Merge results from two sources, deduplicate by title, keep best score."""
        seen_titles = {}
        
        for r in source1:
            title = str(r.get('title', r.get('track_name', ''))).lower().strip()
            if title and title != 'unknown' and title != 'nan':
                seen_titles[title] = r
        
        for r in source2:
            title = str(r.get('title', r.get('track_name', ''))).lower().strip()
            if title and title != 'unknown' and title != 'nan':
                if title not in seen_titles:
                    seen_titles[title] = r
                else:
                    # Keep higher score
                    existing_score = float(seen_titles[title].get('score', 0))
                    new_score = float(r.get('score', r.get('similarity', 0)))
                    if new_score > existing_score:
                        seen_titles[title] = r
        
        merged = list(seen_titles.values())
        merged.sort(key=lambda x: float(x.get('score', x.get('similarity', 0))), reverse=True)
        return merged[:15]
    
    def _boost_language_matches(self, results: List[Dict], language: str) -> List[Dict]:
        """Boost results that match the requested language to the top."""
        lang_code_map = {
            'Hindi': 'hi', 'Tamil': 'ta', 'Telugu': 'te',
            'Malayalam': 'ml', 'Kannada': 'kn', 'Bengali': 'bn',
            'Marathi': 'mr', 'Punjabi': 'pa', 'Korean': 'ko',
            'Japanese': 'ja', 'English': 'en', 'Bollywood': 'hi',
            'South Indian': None
        }
        target_code = lang_code_map.get(language, language.lower()[:2] if language else '')
        
        if not target_code:
            return results
        
        matching = []
        other = []
        
        for r in results:
            item_lang = str(r.get('original_language', r.get('language', ''))).lower()
            if item_lang == target_code:
                matching.append(r)
            else:
                other.append(r)
        
        # Put matching items first, then fill with others
        return matching + other
    
    def _handle_mood_search(self, entities: Dict) -> List[Dict]:
        """Handle mood-based search with genre mapping."""
        mood = entities.get('mood', '')
        query = entities.get('query', mood)
        media_type = entities.get('media_type', 'all')
        language = entities.get('language', '')
        
        # Map moods to search-friendly queries
        mood_queries = {
            'happy': 'comedy fun lighthearted upbeat',
            'sad': 'emotional drama heartfelt moving',
            'romantic': 'romance love relationship couple',
            'action': 'action adventure thrilling exciting',
            'relaxing': 'calm peaceful gentle soothing',
            'angry': 'intense aggressive powerful raw',
            'scary': 'horror thriller suspense scary dark',
            'inspirational': 'inspirational motivating uplifting triumph'
        }
        
        search_query = f"{mood_queries.get(mood, mood)} {query}"
        if language:
            search_query += f" {language}"
        
        where_filter = self._build_filters(language)
        
        results = []
        if self.vector_db:
            results = self._search_chromadb(search_query, media_type, where_filter)
        
        return results
    
    def _handle_follow_up(self, user_message: str) -> Dict:
        """Handle follow-up questions about previous results."""
        if not self.last_results:
            return {
                "response": "I don't have any previous recommendations to reference. What would you like me to find?",
                "results": [],
                "intent": "follow_up",
                "suggestions": ["Find a comedy movie", "Best Hindi songs", "Suggest a thriller"]
            }
        
        # Try LLM follow-up handling
        response = self.llama.handle_follow_up(user_message, self.last_results)
        
        if response == "SEARCH_SIMILAR":
            # Do similarity search based on last results
            if self.last_results:
                first_title = self.last_results[0].get('title', '')
                results = self._handle_search({'query': f"similar to {first_title}", 
                                               'media_type': self.last_entities.get('media_type', 'all')})
                self.last_results = results
                response_text = self.llama.generate_response('search', self.last_entities, results)
                return {
                    "response": response_text,
                    "results": self._serialize_results(results[:8]),
                    "intent": "search",
                    "suggestions": self._get_suggestions('search', self.last_entities)
                }
        
        if response:
            self.llama.add_to_history("user", user_message)
            self.llama.add_to_history("assistant", response)
            
            return {
                "response": response,
                "results": self._serialize_results(self.last_results[:3]),
                "intent": "follow_up",
                "suggestions": ["Find something similar", "Different genre", "What else do you recommend?"]
            }
        
        # Fallback - treat as new search
        intent, entities = self.llama._rule_based_intent(user_message)
        return self.process_message(user_message)
    
    def _handle_explain(self, entities: Dict) -> Dict:
        """Handle explain intent."""
        query = entities.get('query', '')
        
        if self.last_results:
            response = "Here's more about what I recommended:\n\n"
            for i, item in enumerate(self.last_results[:3], 1):
                title = item.get('title', item.get('track_name', 'Unknown'))
                overview = item.get('overview', '')[:300]
                rating = item.get('rating', item.get('vote_average', 0))
                genres = item.get('genres', '')
                cast = item.get('cast', '')
                director = item.get('director', '')
                
                response += f"**{i}. {title}**"
                if rating: response += f" ⭐{float(rating):.1f}"
                response += "\n"
                if genres: response += f"🎭 {genres}\n"
                if director: response += f"🎬 Directed by {director}\n"
                if cast: response += f"👥 {cast}\n"
                if overview: response += f"📝 {overview}\n"
                response += "\n"
            
            return {
                "response": response,
                "results": self._serialize_results(self.last_results[:3]),
                "intent": "explain",
                "suggestions": ["Tell me more about #1", "Find something similar", "Show me different options"]
            }
        
        return {
            "response": "I don't have anything to explain yet. What would you like me to find for you?",
            "results": [],
            "intent": "explain",
            "suggestions": ["Find a comedy movie", "Suggest some music", "I want action"]
        }
    
    def _handle_chat(self, entities: Dict) -> Dict:
        """Handle general chat."""
        message = entities.get('message', '')
        
        greetings = ['hi', 'hello', 'hey', 'namaste', 'hii', 'yo', 'sup']
        if any(g in message.lower().split() for g in greetings):
            response = ("Hey! 👋 I'm your entertainment buddy!\n\n"
                       "I can help you find **movies**, **TV shows**, and **songs** — "
                       "including Bollywood, South Indian cinema, and international content.\n\n"
                       "Try asking me:\n"
                       "• \"Best Hindi thriller movies\"\n"
                       "• \"I'm feeling romantic\"\n"
                       "• \"Suggest Tamil action movies\"\n"
                       "• \"Chill songs for studying\"\n\n"
                       "What are you in the mood for? 🎬")
        else:
            pref = self.llama.get_preference_summary()
            context = f"\n\n📊 Your preferences so far: {pref}" if "No preferences" not in pref else ""
            response = ("I'm here to help you discover great entertainment! You can:\n\n"
                       "🎬 Ask for movie recommendations\n"
                       "📺 Search for TV shows and web series\n"
                       "🎵 Find songs by mood or genre\n"
                       "🇮🇳 Explore Indian regional cinema\n"
                       f"\nWhat sounds good?{context}")
        
        return {
            "response": response,
            "results": [],
            "intent": "chat",
            "suggestions": ["Best Bollywood movies 2024", "I'm feeling chill", "Telugu action movies"]
        }
    
    # ================================================================
    # CHROMADB SEARCH
    # ================================================================
    
    def _search_chromadb(self, query: str, media_type: str = 'all', 
                         where_filter: Dict = None, top_k: int = 30) -> List[Dict]:
        """Search ChromaDB with hybrid vector + metadata approach.
        
        Fetches a wide candidate pool for downstream re-ranking.
        """
        if not self.vector_db:
            return []
        
        results = []
        
        try:
            model = self._get_model()
            query_embedding = model.encode(query)
            
            collections = []
            if media_type in ('movie', 'movies', 'all'):
                collections.append('movies')
            if media_type in ('tv', 'tv_shows', 'series', 'tv show', 'all'):
                collections.append('tv_shows')
            if media_type in ('music', 'songs', 'song', 'all'):
                collections.append('songs')
            
            for coll_name in collections:
                try:
                    # Wide retrieval — re-ranker will filter later
                    per_coll_k = top_k if media_type != 'all' else max(10, top_k // len(collections))
                    search_results = self.vector_db.search(
                        coll_name, 
                        query_embedding, 
                        top_k=per_coll_k,
                        where=where_filter
                    )
                    
                    # Add source collection info
                    for r in search_results:
                        r['source_collection'] = coll_name
                    
                    results.extend(search_results)
                except Exception as e:
                    print(f"Search error in {coll_name}: {e}")
                    # Retry without filter
                    if where_filter:
                        try:
                            search_results = self.vector_db.search(
                                coll_name, query_embedding, top_k=per_coll_k
                            )
                            for r in search_results:
                                r['source_collection'] = coll_name
                            results.extend(search_results)
                        except:
                            pass
            
            # Sort by score (similarity)
            results.sort(key=lambda x: x.get('score', 0), reverse=True)
            
        except Exception as e:
            print(f"ChromaDB search error: {e}")
        
        return results[:top_k]
    
    def _build_filters(self, language: str = None, year: int = None, 
                       genre: str = None) -> Optional[Dict]:
        """Build ChromaDB metadata filter."""
        conditions = []
        
        # Language filter
        if language:
            lang_code_map = {
                'Hindi': 'hi', 'Tamil': 'ta', 'Telugu': 'te',
                'Malayalam': 'ml', 'Kannada': 'kn', 'Bengali': 'bn',
                'Marathi': 'mr', 'Punjabi': 'pa', 'Korean': 'ko',
                'Japanese': 'ja', 'English': 'en', 'Indian': None,
                'South Indian': None
            }
            
            lang_code = lang_code_map.get(language)
            if lang_code:
                conditions.append({"original_language": {"$eq": lang_code}})
            elif language in ('Indian', 'South Indian'):
                indian_codes = ['hi', 'ta', 'te', 'ml', 'kn', 'bn', 'mr', 'pa']
                if language == 'South Indian':
                    indian_codes = ['ta', 'te', 'ml', 'kn']
                conditions.append({"original_language": {"$in": indian_codes}})
        
        # Year filter
        if year:
            conditions.append({"year": {"$gte": year - 1}})
            conditions.append({"year": {"$lte": year + 1}})
        
        if len(conditions) == 0:
            return None
        elif len(conditions) == 1:
            return conditions[0]
        else:
            return {"$and": conditions}
    
    def _recommender_fallback(self, query: str, media_type: str) -> List[Dict]:
        """File-based recommenders — richer data with proper embeddings."""
        results = []
        import os
        try:
            if media_type in ('movie', 'movies', 'all'):
                from recommenders.movie_recommender import MovieRecommender
                rec = MovieRecommender()
                csv = "data/movies/movies_merged.csv" if os.path.exists("data/movies/movies_merged.csv") else "data/movies/movies.csv"
                rec.load_data(csv, "data/movies/embeddings.npy")
                results.extend(rec.search(query, top_k=8, min_rating=0))
            if media_type in ('tv', 'tv_shows', 'series', 'all'):
                from recommenders.tv_recommender import TVRecommender
                rec = TVRecommender()
                rec.load_data("data/tv_shows/tv_shows.csv", "data/tv_shows/embeddings.npy")
                results.extend(rec.search(query, top_k=8))
            if media_type in ('music', 'songs', 'song', 'all'):
                from recommenders.song_recommender import SongRecommender
                rec = SongRecommender()
                csv = "data/songs/songs_merged.csv" if os.path.exists("data/songs/songs_merged.csv") else "data/music/songs.csv"
                rec.load_songs(csv)
                emb_path = "data/songs/embeddings.npy"
                if os.path.exists(emb_path):
                    rec.load_embeddings(emb_path)
                    results.extend(rec.search(query, top_k=8))
        except Exception as e:
            print(f"Recommender fallback error: {e}")
        return results
    
    # ================================================================
    # HELPERS
    # ================================================================
    
    def _serialize_results(self, results: List[Dict]) -> List[Dict]:
        """Ensure results are JSON-serializable."""
        import math
        serialized = []
        for r in results:
            clean = {}
            for k, v in r.items():
                if v is None:
                    clean[k] = None
                elif isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                    clean[k] = 0
                elif isinstance(v, (int, float, str, bool)):
                    clean[k] = v
                else:
                    clean[k] = str(v)
            serialized.append(clean)
        return serialized
    
    def _get_suggestions(self, intent: str, entities: Dict) -> List[str]:
        """Get contextual follow-up suggestions."""
        language = entities.get('language', '')
        mood = entities.get('mood', '')
        genre = entities.get('genre', '')
        media_type = entities.get('media_type', '')
        
        if intent == 'mood':
            suggestions = [
                f"More {mood} content",
                "Something different",
            ]
            if not language:
                suggestions.append("Hindi movies only")
            else:
                suggestions.append(f"Only {language}")
            return suggestions
        
        elif intent == 'search':
            suggestions = ["Tell me more about #1"]
            if language:
                suggestions.append(f"More {language} content")
            else:
                suggestions.append("Indian movies")
            suggestions.append("Different genre")
            return suggestions
        
        else:
            # Dynamic suggestions based on preferences
            prefs = self.llama.user_preferences
            if prefs['liked_genres']:
                top_genre = max(prefs['liked_genres'], key=prefs['liked_genres'].get)
                return [f"More {top_genre}", "Something new", "Indian movies"]
            return ["Best Bollywood movies", "I'm feeling chill", "Telugu action"]


# Singleton
_conversation_manager = None

def get_conversation_manager() -> ConversationManager:
    """Get or create global ConversationManager instance."""
    global _conversation_manager
    if _conversation_manager is None:
        _conversation_manager = ConversationManager()
    return _conversation_manager


if __name__ == "__main__":
    # Test conversation flow
    manager = ConversationManager()
    
    test_messages = [
        "Hi there!",
        "I want to watch a good Hindi thriller",
        "Tell me more about #1",
        "Something similar but in Tamil",
        "I'm feeling romantic",
        "Best Telugu movies of 2024",
        "Why did you recommend those?"
    ]
    
    for msg in test_messages:
        print(f"\n{'='*60}")
        print(f"User: {msg}")
        result = manager.process_message(msg)
        print(f"Bot: {result['response']}")
        print(f"Intent: {result['intent']}")
        print(f"Results: {len(result.get('results', []))}")
        print(f"Suggestions: {result.get('suggestions', [])}")
