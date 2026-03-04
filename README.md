# 🎬 Hybrid Entertainment Bot

An AI-powered entertainment recommendation chatbot that delivers **personalized movie, TV show, and music recommendations** through a Netflix-style web dashboard. Built with a production-grade hybrid retrieval pipeline, ML re-ranking, and conversational AI.

> ⚠️ **Status:** Under active development

---

## ✨ Key Features

- **Conversational AI Chatbot** — Natural language interface powered by LLaMA (phi3:mini via Ollama) for intent detection, entity extraction, and explainable recommendations. Falls back to rule-based NLU when LLM is unavailable.
- **Hybrid Search Pipeline** — Combines ChromaDB vector similarity search with metadata filtering, followed by file-based recommender fallback for broader coverage.
- **ML Re-Ranker** — Multi-signal scoring using keyword/genre matching, user preference alignment, popularity-recency boost, and genre diversity injection (Simpson's Diversity Index).
- **Multi-Domain Recommendations** — Separate recommender engines for **Movies**, **TV Shows**, and **Songs**, each with semantic embeddings (BAAI/bge-small-en-v1.5).
- **Mood-Based Discovery** — Supports mood keywords (happy, sad, romantic, energetic, calm, party) mapped to genre combinations.
- **Explainable AI** — Every recommendation includes a "why" explanation detailing genre match, rating, and relevance.
- **Netflix-Style Web Dashboard** — Flask-powered frontend with poster/artwork fetching via TMDB & Spotify APIs, streaming availability, and YouTube trailer integration.
- **Session-Aware Conversations** — Conversation memory, follow-up handling, user preference profiling, and contextual suggestions.
- **Evaluation Framework** — Built-in evaluation pipeline with relevance metrics and test cases.

---

## 🏗️ Architecture

```
hybrid_entertainment_bot/
│
├── chatbot/                    # Core chatbot application
│   ├── entertainment_chatbot.py   # Flask app with Netflix-style dashboard & API routes
│   ├── conversation_manager.py    # Session management, hybrid search, follow-ups
│   └── llama_client.py            # LLaMA/Ollama NLU client with rule-based fallback
│
├── recommenders/               # Domain-specific recommendation engines
│   ├── movie_recommender.py       # Content-based + semantic movie search
│   ├── tv_recommender.py          # TV show recommender
│   └── song_recommender.py        # Song search with popularity boosting
│
├── models/                     # ML models
│   ├── reranker.py                # Multi-signal re-ranking with diversity injection
│   └── user_profile.py            # User preference tracking & profiling
│
├── collectors/                 # Data collection modules
│   ├── tmdb_collector.py          # TMDB API movie/TV data collector
│   └── spotify_collector.py       # Spotify API song data collector
│
├── database/                   # Data storage
│   └── vector_store.py            # ChromaDB vector store management
│
├── evaluation/                 # Quality evaluation
│   ├── evaluate_pipeline.py       # End-to-end evaluation pipeline
│   ├── metrics.py                 # Relevance & quality metrics
│   └── test_cases.json            # Evaluation test cases
│
├── pipeline/                   # Data processing
│   └── orchestrator.py            # Data pipeline orchestration
│
├── scripts/                    # Utility scripts
├── tests/                      # Test suite
└── app.py                      # Standalone Flask API server
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| **Backend** | Python, Flask |
| **LLM / NLU** | LLaMA (phi3:mini) via Ollama, rule-based fallback |
| **Embeddings** | Sentence Transformers (BAAI/bge-small-en-v1.5) |
| **Vector Search** | ChromaDB, FAISS (HNSW index) |
| **ML** | scikit-learn (cosine similarity), custom re-ranker |
| **Data APIs** | TMDB API, Spotify API, OMDb API |
| **Data Processing** | Pandas, NumPy |
| **Frontend** | HTML/CSS/JS (served via Flask) |

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com/) (optional, for LLM-powered NLU)

### Installation

```bash
# Clone the repository
git clone https://github.com/jeet-1236/hybrid_entertainment_bot.git
cd hybrid_entertainment_bot

# Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# Install dependencies
pip install flask pandas numpy sentence-transformers scikit-learn chromadb requests

# (Optional) Pull LLaMA model for conversational AI
ollama pull phi3:mini
```

### Configuration

Create a `.env` file in the project root:
```env
TMDB_API_KEY=your_tmdb_api_key
SPOTIFY_ID=your_spotify_client_id
SPOTIFY_SECRET=your_spotify_client_secret
```

### Run

```bash
# Start the chatbot dashboard
python chatbot/entertainment_chatbot.py

# Visit http://localhost:5000
```

---

## 📊 How It Works

```mermaid
graph LR
    A[User Query] --> B[LLaMA NLU / Rule-Based]
    B --> C{Intent}
    C -->|search| D[Hybrid Retrieval]
    C -->|mood| E[Mood → Genre Mapping]
    C -->|follow_up| F[Context Lookup]
    C -->|chat| G[Conversational Response]
    D --> H[ChromaDB Vector Search]
    D --> I[File-Based Recommenders]
    H --> J[Merge & Deduplicate]
    I --> J
    E --> J
    J --> K[ML Re-Ranker]
    K --> L[Diversity Injection]
    L --> M[Explainable Results]
    M --> N[Netflix-Style Dashboard]
```

1. **Intent Detection** — LLaMA or rule-based NLU classifies the query (search, mood, follow-up, explain, chat)
2. **Broad Retrieval** — Fetches 30 candidates via ChromaDB vector search + metadata filters
3. **Recommender Fallback** — Supplements results from domain-specific embedding-based recommenders
4. **Re-Ranking** — Scores candidates on keyword match, user preferences, popularity, and recency
5. **Diversity Injection** — Greedy re-ordering to ensure genre variety in top results
6. **Explanation** — Generates per-item "why" explanations for transparency

---

## 📝 License

This project is for educational and portfolio purposes.

---

## 🙋 Author

**jeet-1236**
- [GitHub](https://github.com/jeet-1236)
