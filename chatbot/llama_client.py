"""
LLaMA Client for conversational chatbot with Explainable AI.

Features:
- LLM-powered intent detection (phi3:mini via Ollama)
- Rich natural language explanations for recommendations
- Conversation memory and preference tracking
- Fallback to rule-based NLU if Ollama not available
"""

import requests
import json
import re
from typing import Dict, List, Any, Optional, Tuple


class LlamaClient:
    """
    Client for local LLaMA model via Ollama API.
    Uses phi3:mini for intent detection and explanation generation.
    Falls back to rule-based NLU if Ollama is not available.
    """
    
    def __init__(self, model_name: str = "phi3:mini", base_url: str = "http://localhost:11434"):
        self.model_name = model_name
        self.base_url = base_url
        self.ollama_available = self._check_ollama()
        
        if self.ollama_available:
            print(f"✓ Ollama connected with model: {model_name}")
        else:
            print("⚠ Ollama not available, using rule-based NLU")
        
        # Conversation history
        self.conversation_history: List[Dict] = []
        
        # User preference profile (learned from conversation)
        self.user_preferences = {
            "liked_genres": {},      # genre -> count
            "liked_languages": {},   # language -> count
            "liked_moods": {},       # mood -> count
            "disliked_genres": {},
            "search_history": [],    # recent queries
        }
    
    def _check_ollama(self) -> bool:
        """Check if Ollama is running."""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=3)
            return response.ok
        except:
            return False
    
    # ================================================================
    # LLM GENERATION
    # ================================================================
    
    def generate(self, prompt: str, system_prompt: str = None, max_tokens: int = 500) -> str:
        """Generate response from LLaMA model."""
        if not self.ollama_available:
            return self._fallback_generate(prompt)
        
        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model_name,
                    "prompt": prompt,
                    "system": system_prompt or self._get_system_prompt(),
                    "stream": False,
                    "options": {
                        "num_predict": max_tokens,
                        "temperature": 0.7,
                        "top_p": 0.9
                    }
                },
                timeout=60
            )
            
            if response.ok:
                return response.json().get("response", "").strip()
            else:
                return self._fallback_generate(prompt)
        except Exception as e:
            print(f"Ollama error: {e}")
            return self._fallback_generate(prompt)
    
    # ================================================================
    # INTENT DETECTION
    # ================================================================
    
    def detect_intent(self, user_message: str) -> Tuple[str, Dict]:
        """
        Detect user intent from message using LLM or rule-based fallback.
        
        Returns:
            (intent, entities)
            intent: search, recommend, explain, chat, mood, follow_up
            entities: extracted entities (query, genre, year, mood, etc.)
        """
        message_lower = user_message.lower().strip()
        
        # Follow-up detection (refers to previous results)
        if self._is_follow_up(message_lower):
            return 'follow_up', {'query': user_message, 'original_message': message_lower}
        
        # Try LLM intent detection if available
        if self.ollama_available:
            return self._llm_detect_intent(user_message)
        
        # Rule-based fallback
        return self._rule_based_intent(user_message)
    
    def _is_follow_up(self, message: str) -> bool:
        """Check if message refers to previous results."""
        follow_up_patterns = [
            r'(?:tell|more|about)\s+(?:#?\d|the\s+(?:first|second|third|last))',
            r'(?:number|#)\s*\d',
            r'(?:similar|like)\s+(?:that|this|those|the\s+(?:first|last))',
            r'^(?:more|details|explain)',
            r'why\s+(?:did|do)\s+you\s+(?:pick|choose|recommend|suggest)',
        ]
        return any(re.search(p, message) for p in follow_up_patterns)
    
    def _llm_detect_intent(self, user_message: str) -> Tuple[str, Dict]:
        """Use LLM to detect intent and extract entities."""
        prompt = f"""Classify this user message into one intent and extract entities.

User message: "{user_message}"

Reply ONLY with a JSON object like this, nothing else:
{{"intent": "search|mood|explain|chat", "entities": {{"query": "...", "genre": "...", "mood": "...", "media_type": "movie|tv|music|all", "language": "...", "year": null}}}}

Rules:
- intent "mood" if user mentions feelings (happy, sad, romantic, chill, angry)
- intent "search" if looking for specific content
- intent "explain" if asking why/how
- intent "chat" for greetings or general talk
- media_type: "movie", "tv", "music", or "all"
- language: "hindi", "tamil", "telugu", etc. if mentioned
- Set missing fields to null"""

        try:
            response = self.generate(prompt, system_prompt="You are a JSON classifier. Output only valid JSON.", max_tokens=200)
            
            # Extract JSON from response
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group())
                intent = data.get("intent", "search")
                entities = {k: v for k, v in data.get("entities", {}).items() if v is not None}
                if "query" not in entities:
                    entities["query"] = user_message
                return intent, entities
        except Exception as e:
            print(f"LLM intent error: {e}")
        
        # Fallback
        return self._rule_based_intent(user_message)
    
    def _rule_based_intent(self, user_message: str) -> Tuple[str, Dict]:
        """Rule-based intent detection (fallback)."""
        message_lower = user_message.lower()
        words = message_lower.split()
        
        # Greeting detection (first priority)
        greetings = ['hi', 'hello', 'hey', 'namaste', 'hii', 'yo', 'sup', 'howdy', 
                      'greetings', 'hola', 'namaskar', 'helo']
        if any(g in words for g in greetings) and len(words) <= 4:
            return 'chat', {'message': user_message}
        
        # Thank you / goodbye
        if any(kw in message_lower for kw in ['thank', 'thanks', 'bye', 'goodbye', 'see you']):
            return 'chat', {'message': user_message}
        
        # Mood-based intent
        mood_keywords = {
            'happy': ['happy', 'cheerful', 'upbeat', 'joyful', 'party', 'dance', 'energetic', 'fun'],
            'sad': ['sad', 'emotional', 'crying', 'heartbreak', 'melancholy', 'blue', 'depressing'],
            'romantic': ['romantic', 'love', 'romance', 'date night', 'couple', 'valentines'],
            'action': ['action', 'thrilling', 'adventure', 'exciting', 'adrenaline', 'intense'],
            'relaxing': ['relaxing', 'chill', 'calm', 'peaceful', 'lofi', 'ambient', 'soothing'],
            'angry': ['angry', 'aggressive', 'intense', 'rage', 'fired up'],
            'scary': ['scary', 'horror', 'creepy', 'spooky', 'terrifying', 'frightening'],
            'inspirational': ['inspirational', 'motivating', 'uplifting', 'inspiring', 'motivated']
        }
        
        for mood, keywords in mood_keywords.items():
            if any(kw in message_lower for kw in keywords):
                return 'mood', {'mood': mood, 'query': user_message, **self._extract_entities(user_message)}
        
        # Search/find intent
        if any(kw in message_lower for kw in ['find', 'search', 'looking for', 'show me', 'give me', 
                                                'suggest', 'recommend', 'want to watch', 'want to listen']):
            return 'search', self._extract_entities(user_message)
        
        # Genre-specific intent
        genres = ['action', 'comedy', 'drama', 'horror', 'thriller', 'romance', 'sci-fi', 
                  'fantasy', 'documentary', 'animation', 'bollywood', 'hip-hop', 'pop', 
                  'rock', 'classical', 'rap', 'indie', 'k-drama', 'anime', 'biographical']
        for genre in genres:
            if genre in message_lower:
                return 'search', {'query': user_message, 'genre': genre, **self._extract_entities(user_message)}
        
        # Media type intent
        if any(kw in message_lower for kw in ['movie', 'film', 'movies', 'films']):
            return 'search', {'query': user_message, 'media_type': 'movie', **self._extract_entities(user_message)}
        if any(kw in message_lower for kw in ['song', 'music', 'songs', 'track', 'playlist']):
            return 'search', {'query': user_message, 'media_type': 'music', **self._extract_entities(user_message)}
        if any(kw in message_lower for kw in ['tv', 'series', 'show', 'shows', 'web series']):
            return 'search', {'query': user_message, 'media_type': 'tv', **self._extract_entities(user_message)}
        
        # Explain intent
        if any(kw in message_lower for kw in ['why', 'explain', 'tell me more', 'about', 'what is']):
            return 'explain', {'query': user_message}
        
        # Default to search for short messages
        if len(user_message.split()) <= 6 or any(kw in message_lower for kw in ['want', 'need', 'like', 'best']):
            return 'search', {'query': user_message, **self._extract_entities(user_message)}
        
        # General chat
        return 'chat', {'message': user_message}
    
    def _extract_entities(self, message: str) -> Dict:
        """Extract entities from message."""
        entities = {'query': message}
        message_lower = message.lower()
        
        # Extract year
        year_match = re.search(r'\b(19|20)\d{2}\b', message)
        if year_match:
            entities['year'] = int(year_match.group())
        
        # Extract media type
        if any(kw in message_lower for kw in ['movie', 'film']):
            entities['media_type'] = 'movie'
        elif any(kw in message_lower for kw in ['song', 'music', 'track']):
            entities['media_type'] = 'music'
        elif any(kw in message_lower for kw in ['tv', 'series', 'show', 'web series']):
            entities['media_type'] = 'tv'
        
        # Extract language/region
        lang_map = {
            'hindi': 'Hindi', 'bollywood': 'Hindi',
            'tamil': 'Tamil', 'kollywood': 'Tamil', 'tollywood': 'Telugu',
            'telugu': 'Telugu', 'malayalam': 'Malayalam', 'mollywood': 'Malayalam',
            'kannada': 'Kannada', 'sandalwood': 'Kannada',
            'bengali': 'Bengali', 'tollywood bengali': 'Bengali',
            'marathi': 'Marathi', 'punjabi': 'Punjabi',
            'indian': 'Indian', 'south indian': 'South Indian',
            'korean': 'Korean', 'k-drama': 'Korean',
            'japanese': 'Japanese', 'anime': 'Japanese',
            'english': 'English', 'hollywood': 'English'
        }
        for keyword, lang in lang_map.items():
            if keyword in message_lower:
                entities['language'] = lang
                break
        
        return entities
    
    # ================================================================
    # RESPONSE GENERATION WITH EXPLANATIONS
    # ================================================================
    
    def generate_response(
        self,
        intent: str,
        entities: Dict,
        results: List[Dict] = None,
        context: str = None
    ) -> str:
        """
        Generate a conversational response with detailed explanations.
        Uses LLM for rich natural language or rule-based for fast fallback.
        """
        if not results:
            return self._no_results_response(entities)
        
        # Update user preferences
        self._update_preferences(entities)
        
        # Try LLM-powered explanation
        if self.ollama_available:
            return self._llm_generate_response(intent, entities, results)
        
        # Fallback to rule-based explanations
        return self._rule_based_response(intent, entities, results)
    
    def _llm_generate_response(self, intent: str, entities: Dict, results: List[Dict]) -> str:
        """Use LLM to generate rich, explanatory response."""
        # Build context about results
        results_text = ""
        for i, item in enumerate(results[:5], 1):
            title = item.get('title', item.get('track_name', 'Unknown'))
            rating = item.get('rating', item.get('vote_average', 0))
            year = item.get('year', item.get('release_year', ''))
            genres = item.get('genres', item.get('genre', ''))
            overview = item.get('overview', '')[:150]
            language = item.get('language', item.get('original_language', ''))
            cast = item.get('cast', '')
            director = item.get('director', '')
            score = item.get('score', 0)
            
            results_text += f"\n{i}. Title: {title}"
            if year: results_text += f", Year: {year}"
            if rating: results_text += f", Rating: {rating}"
            if genres: results_text += f", Genres: {genres}"
            if language: results_text += f", Language: {language}"
            if director: results_text += f", Director: {director}"
            if cast: results_text += f", Cast: {cast}"
            if overview: results_text += f", Plot: {overview}"
            results_text += f", Match Score: {score:.2f}" if score else ""
        
        query = entities.get('query', '')
        mood = entities.get('mood', '')
        genre = entities.get('genre', '')
        
        prompt = f"""You are an entertainment recommendation assistant. The user asked: "{query}"
{"Their mood: " + mood if mood else ""}
{"Preferred genre: " + genre if genre else ""}

Here are the matching results:{results_text}

Write a friendly, natural response that:
1. BRIEFLY introduces the recommendations (1 line)
2. For each item (top 3-5), explain WHY it matches their request
3. Mention standout features (rating, cast, unique aspects)
4. End with a follow-up question

Keep it concise but engaging. Use emojis sparingly. Format titles in bold with **title**.
Do NOT use numbered lists with "1." - use emoji bullets instead (🎬, 📺, 🎵)."""

        response = self.generate(prompt, max_tokens=500)
        
        if response and len(response) > 50:
            return response
        
        # Fallback if LLM response is too short
        return self._rule_based_response(intent, entities, results)
    
    def _rule_based_response(self, intent: str, entities: Dict, results: List[Dict]) -> str:
        """Generate detailed rule-based response with explanations."""
        query = entities.get('query', '')
        genre = entities.get('genre', '')
        mood = entities.get('mood', '')
        language = entities.get('language', '')
        
        # Opening line
        if mood:
            openers = {
                'happy': "Here's some entertainment to keep those good vibes going! 🎉",
                'sad': "These picks will give you all the feels 💙",
                'romantic': "Perfect picks for a romantic mood 💕",
                'action': "Get ready for some adrenaline! 💥",
                'relaxing': "Time to unwind with these chill picks 🌊",
                'angry': "Channel that energy with these intense picks 🔥",
                'scary': "Brace yourself for some thrills and chills 👻",
                'inspirational': "These will lift your spirits! ⭐"
            }
            opening = openers.get(mood, f"For your {mood} mood, check these out!")
        elif language:
            opening = f"Found some great {language} content for you! 🇮🇳"
        elif genre:
            opening = f"Here are my top {genre} picks:"
        else:
            opening = "Based on your request, here's what I recommend:"
        
        # Results with explanations
        result_lines = []
        media_emojis = {'movie': '🎬', 'tv': '📺', 'music': '🎵'}
        
        for i, item in enumerate(results[:5], 1):
            title = item.get('title', item.get('track_name', 'Unknown'))
            rating = item.get('rating', item.get('vote_average', 0))
            year = item.get('year', item.get('release_year', ''))
            genres = item.get('genres', item.get('genre', ''))
            overview = item.get('overview', '')
            lang = item.get('language', item.get('original_language', ''))
            cast = item.get('cast', '')
            director = item.get('director', '')
            score = item.get('score', 0)
            
            # Determine media type
            media_type = 'movie'
            if item.get('first_air_date') or 'tv' in str(item.get('id', '')):
                media_type = 'tv'
            elif item.get('track_name') or item.get('artist_name'):
                media_type = 'music'
            
            emoji = media_emojis.get(media_type, '🎬')
            
            # Build item line
            line = f"{emoji} **{title}**"
            if year:
                line += f" ({year})"
            if rating and float(rating) > 0:
                line += f" ⭐{float(rating):.1f}"
            
            # Generate explanation
            explanation = self._generate_item_explanation(item, entities)
            if explanation:
                line += f"\n   {explanation}"
            
            # Add overview snippet
            if overview and len(str(overview)) > 20:
                clean_overview = str(overview).replace('\n', ' ')[:120]
                line += f"\n   📝 {clean_overview}..."
            
            result_lines.append(line)
        
        response = f"{opening}\n\n" + "\n\n".join(result_lines)
        
        # Follow-up
        response += "\n\n💬 Want to know more about any of these? Or try a different mood?"
        
        return response
    
    def _generate_item_explanation(self, item: Dict, entities: Dict) -> str:
        """Generate WHY this item was recommended."""
        reasons = []
        
        # Rating-based
        rating = item.get('rating', item.get('vote_average', 0))
        if rating:
            rating = float(rating)
            if rating >= 8.0:
                reasons.append("critically acclaimed")
            elif rating >= 7.0:
                reasons.append("highly rated")
        
        # Genre match
        genres = str(item.get('genres', item.get('genre', '')))
        user_genre = entities.get('genre', '')
        if user_genre and user_genre.lower() in genres.lower():
            reasons.append(f"matches your {user_genre} preference")
        
        # Mood match
        mood = entities.get('mood', '')
        if mood:
            mood_genre_map = {
                'happy': ['comedy', 'animation', 'family', 'music'],
                'sad': ['drama', 'romance'],
                'romantic': ['romance', 'drama'],
                'action': ['action', 'adventure', 'thriller'],
                'relaxing': ['animation', 'family', 'documentary'],
                'scary': ['horror', 'thriller', 'mystery'],
                'inspirational': ['drama', 'biography', 'documentary']
            }
            matching_genres = mood_genre_map.get(mood, [])
            genre_matches = [g for g in matching_genres if g.lower() in genres.lower()]
            if genre_matches:
                reasons.append(f"the {'/'.join(genre_matches)} elements fit your {mood} mood")
            else:
                reasons.append(f"great for a {mood} mood")
        
        # Language match
        user_lang = entities.get('language', '')
        item_lang = item.get('language', item.get('original_language', ''))
        if user_lang and user_lang.lower() in str(item_lang).lower():
            reasons.append(f"{user_lang} content as requested")
        
        # Cast/director highlight
        director = item.get('director', '')
        cast = item.get('cast', '')
        if director:
            reasons.append(f"directed by {director}")
        elif cast:
            first_actor = cast.split(',')[0].strip()
            if first_actor:
                reasons.append(f"starring {first_actor}")
        
        # Popularity
        popularity = item.get('popularity', 0)
        if popularity and float(popularity) > 100:
            reasons.append("trending now")
        
        # Similarity score
        score = item.get('score', 0)
        if score and float(score) > 0.7:
            reasons.append(f"strong match ({float(score)*100:.0f}%)")
        
        if reasons:
            return "💡 " + " • ".join(reasons[:3])
        return ""
    
    def _no_results_response(self, entities: Dict) -> str:
        """Response when no results found."""
        query = entities.get('query', '')
        suggestions = []
        
        if entities.get('media_type') == 'movie':
            suggestions = ["Try broader search terms", "Ask for a genre like 'comedy movies'", 
                          "Try a mood like 'I want something exciting'"]
        elif entities.get('media_type') == 'music':
            suggestions = ["Try 'happy songs'", "Ask for a genre like 'Bollywood hits'",
                          "Try a mood like 'chill music'"]
        else:
            suggestions = ["Try asking for a genre", "Tell me your mood", "Search for a specific title"]
        
        return f"I couldn't find results for \"{query}\" 😔\n\nTry one of these:\n" + \
               "\n".join(f"• {s}" for s in suggestions)
    
    # ================================================================
    # FOLLOW-UP HANDLING
    # ================================================================
    
    def handle_follow_up(self, message: str, last_results: List[Dict]) -> str:
        """Handle follow-up questions about previous results."""
        message_lower = message.lower()
        
        # Extract which item(s) user is asking about
        num_match = re.search(r'(?:#|number\s*|about\s*)(\d+)', message_lower)
        ordinal_map = {'first': 0, 'second': 1, 'third': 2, 'fourth': 3, 'fifth': 4, 'last': -1}
        
        target_idx = None
        if num_match:
            target_idx = int(num_match.group(1)) - 1
        else:
            for word, idx in ordinal_map.items():
                if word in message_lower:
                    target_idx = idx
                    break
        
        if target_idx is not None and last_results:
            if target_idx < 0:
                target_idx = len(last_results) + target_idx
            if 0 <= target_idx < len(last_results):
                item = last_results[target_idx]
                return self._detailed_explanation(item)
        
        # "Similar to that" / "more like this"
        if any(kw in message_lower for kw in ['similar', 'like that', 'like this', 'more like']):
            return "SEARCH_SIMILAR"  # Signal to conversation manager to do similarity search
        
        # General "why" question
        if 'why' in message_lower and last_results:
            return self._explain_recommendations(last_results[:3])
        
        return None
    
    def _detailed_explanation(self, item: Dict) -> str:
        """Generate a detailed explanation for a single item."""
        title = item.get('title', item.get('track_name', 'Unknown'))
        rating = item.get('rating', item.get('vote_average', 0))
        year = item.get('year', item.get('release_year', ''))
        genres = item.get('genres', item.get('genre', ''))
        overview = item.get('overview', '')
        cast = item.get('cast', '')
        director = item.get('director', '')
        language = item.get('language', item.get('original_language', ''))
        
        # Try LLM for rich explanation
        if self.ollama_available:
            prompt = f"""Tell me about this entertainment item in 3-4 sentences:
Title: {title}
Year: {year}
Rating: {rating}
Genres: {genres}
Overview: {overview}
Director: {director}
Cast: {cast}
Language: {language}

Be enthusiastic and mention what makes it special. Include why someone might enjoy it."""

            response = self.generate(prompt, max_tokens=300)
            if response and len(response) > 30:
                return f"📖 **{title}**\n\n{response}"
        
        # Rule-based detail
        lines = [f"📖 **{title}**"]
        if year: lines.append(f"📅 Year: {year}")
        if rating: lines.append(f"⭐ Rating: {float(rating):.1f}/10")
        if genres: lines.append(f"🎭 Genres: {genres}")
        if director: lines.append(f"🎬 Director: {director}")
        if cast: lines.append(f"👥 Cast: {cast}")
        if language: lines.append(f"🌐 Language: {language}")
        if overview: lines.append(f"\n📝 {str(overview)[:300]}")
        
        return "\n".join(lines)
    
    def _explain_recommendations(self, items: List[Dict]) -> str:
        """Explain why a set of items were recommended."""
        lines = ["Here's why I picked these for you:\n"]
        for i, item in enumerate(items, 1):
            title = item.get('title', item.get('track_name', 'Unknown'))
            score = item.get('score', 0)
            rating = item.get('rating', item.get('vote_average', 0))
            genres = item.get('genres', '')
            
            reasons = []
            if score and float(score) > 0:
                reasons.append(f"matched your query ({float(score)*100:.0f}% relevance)")
            if rating and float(rating) >= 7.0:
                reasons.append(f"excellent rating ({float(rating):.1f}/10)")
            if genres:
                reasons.append(f"genre: {genres}")
            
            lines.append(f"{i}. **{title}** — " + ", ".join(reasons) if reasons else f"{i}. **{title}**")
        
        return "\n".join(lines)
    
    # ================================================================
    # USER PREFERENCE LEARNING
    # ================================================================
    
    def _update_preferences(self, entities: Dict):
        """Update user preference profile from interaction."""
        genre = entities.get('genre', '')
        if genre:
            self.user_preferences['liked_genres'][genre] = \
                self.user_preferences['liked_genres'].get(genre, 0) + 1
        
        language = entities.get('language', '')
        if language:
            self.user_preferences['liked_languages'][language] = \
                self.user_preferences['liked_languages'].get(language, 0) + 1
        
        mood = entities.get('mood', '')
        if mood:
            self.user_preferences['liked_moods'][mood] = \
                self.user_preferences['liked_moods'].get(mood, 0) + 1
        
        query = entities.get('query', '')
        if query:
            self.user_preferences['search_history'].append(query)
            # Keep last 20
            self.user_preferences['search_history'] = self.user_preferences['search_history'][-20:]
    
    def get_preference_summary(self) -> str:
        """Get a text summary of learned user preferences."""
        prefs = self.user_preferences
        parts = []
        
        if prefs['liked_genres']:
            top_genres = sorted(prefs['liked_genres'].items(), key=lambda x: x[1], reverse=True)[:3]
            parts.append(f"Favorite genres: {', '.join(g for g, _ in top_genres)}")
        
        if prefs['liked_languages']:
            top_langs = sorted(prefs['liked_languages'].items(), key=lambda x: x[1], reverse=True)[:2]
            parts.append(f"Preferred languages: {', '.join(l for l, _ in top_langs)}")
        
        if prefs['liked_moods']:
            top_moods = sorted(prefs['liked_moods'].items(), key=lambda x: x[1], reverse=True)[:2]
            parts.append(f"Frequent moods: {', '.join(m for m, _ in top_moods)}")
        
        return " | ".join(parts) if parts else "No preferences learned yet"
    
    # ================================================================
    # SYSTEM PROMPTS
    # ================================================================
    
    def _fallback_generate(self, prompt: str) -> str:
        """Fallback response when Ollama is not available."""
        return "I'm here to help you find great entertainment! Tell me what you're in the mood for — movies, TV shows, or music?"
    
    def _get_system_prompt(self) -> str:
        """System prompt for LLaMA."""
        pref_summary = self.get_preference_summary()
        
        return f"""You are an Entertainment Recommendation Assistant specializing in Indian and international content.

Your personality:
- Friendly, knowledgeable, and enthusiastic about movies, TV shows, and music
- Expert in Bollywood, Tollywood, Kollywood, and regional Indian cinema
- Give concise but insightful responses
- Always explain WHY you're recommending something

When recommending, mention:
1. Why this matches their request
2. Key highlights (rating, director, cast, unique aspects)
3. What makes it special or worth watching

User preferences: {pref_summary}

Keep responses conversational, engaging, and under 300 words."""
    
    # ================================================================
    # CONVERSATION HISTORY
    # ================================================================
    
    def add_to_history(self, role: str, content: str):
        """Add message to conversation history."""
        self.conversation_history.append({
            "role": role,
            "content": content
        })
        # Keep last 10 exchanges
        if len(self.conversation_history) > 20:
            self.conversation_history = self.conversation_history[-20:]
    
    def clear_history(self):
        """Clear conversation history."""
        self.conversation_history = []


# Singleton instance
_llama_client = None

def get_llama_client() -> LlamaClient:
    """Get or create the global LlamaClient instance."""
    global _llama_client
    if _llama_client is None:
        _llama_client = LlamaClient()
    return _llama_client


if __name__ == "__main__":
    # Test the client
    client = LlamaClient()
    
    # Test intent detection
    test_messages = [
        "I want to watch something funny",
        "Find me action movies from 2023",
        "I'm feeling sad, suggest some music",
        "Show me bollywood romantic movies",
        "What's a good thriller to watch?",
        "Tell me more about #2",
        "Why did you recommend that?",
        "Something like that but in Tamil",
        "Best Telugu movies of 2024"
    ]
    
    for msg in test_messages:
        intent, entities = client.detect_intent(msg)
        print(f"\nMessage: {msg}")
        print(f"Intent: {intent}, Entities: {entities}")
