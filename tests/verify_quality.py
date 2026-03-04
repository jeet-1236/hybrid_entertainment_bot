"""
Final verification: TMDB-enriched director search + genre + songs + TV.
ASCII-safe output for Windows cp1252.
"""
import sys, os, io

# Force UTF-8 output to avoid cp1252 encoding errors
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from database.vector_store import VectorDB
from models.reranker import get_reranker
from sentence_transformers import SentenceTransformer

db = VectorDB("data/chromadb")
model = SentenceTransformer('BAAI/bge-small-en-v1.5')
reranker = get_reranker()

print("Collections: movies={:,}, tv={:,}, songs={:,}".format(
    db.get_collection_count('movies'),
    db.get_collection_count('tv_shows'),
    db.get_collection_count('songs')))

PASS = 0
FAIL = 0
ERROR = 0

def test(query, collection, expected_titles=None, expected_genre=None,
         expected_keywords=None, entities=None, label=None, where=None):
    global PASS, FAIL, ERROR
    print("\n" + "="*65)
    print("TEST: {}".format(label or query))
    print("="*65)
    
    try:
        q_emb = model.encode(query)
        raw = db.search(collection, q_emb, top_k=30, where=where)
        
        entities = entities or {'query': query}
        if 'query' not in entities:
            entities['query'] = query
        results = reranker.rerank(raw, entities=entities)[:8]
    except Exception as e:
        print("  [ERROR] {}".format(str(e)[:80]))
        ERROR += 1
        return
    
    if not results:
        print("  [FAIL] No results!")
        FAIL += 1
        return
    
    for i, r in enumerate(results[:5], 1):
        t = r.get('title', '?')[:40]
        g = str(r.get('genres', r.get('genre', '')))[:25]
        rs = r.get('rerank_score', 0)
        d = str(r.get('director', ''))[:25]
        pop = r.get('popularity', 0) or 0
        rat = r.get('vote_average', r.get('rating', 0)) or 0
        extra = "pop={:.0f}".format(pop) if pop else ""
        if rat: extra += " rating={:.1f}".format(rat)
        if d and d != 'nan' and d.strip(): extra += " dir={}".format(d)
        print("  {}. {:40s} | {:25s} | rerank={:.3f} | {}".format(i, t, g, rs, extra))
    
    passed = True
    
    if expected_titles:
        top5 = [str(r.get('title', '')).lower() for r in results[:5]]
        for et in expected_titles:
            found = any(et.lower() in t for t in top5)
            if found:
                print("  [PASS] TITLE: '{}' in top-5".format(et))
            else:
                print("  [FAIL] TITLE MISS: '{}' not in top-5".format(et))
                passed = False
    
    if expected_genre:
        top3_genres = ' '.join([str(r.get('genres', r.get('genre', ''))).lower() for r in results[:3]])
        if expected_genre.lower() in top3_genres:
            print("  [PASS] GENRE: '{}' in top-3".format(expected_genre))
        else:
            print("  [FAIL] GENRE MISS: expected '{}'".format(expected_genre))
            passed = False
    
    if expected_keywords:
        top5_text = ' '.join([
            str(r.get('title', '')) + ' ' + str(r.get('director', '')) + ' ' + str(r.get('artist', ''))
            for r in results[:5]
        ]).lower()
        for kw in expected_keywords:
            if kw.lower() in top5_text:
                print("  [PASS] KEYWORD: '{}' in top-5".format(kw))
            else:
                print("  [FAIL] KEYWORD MISS: '{}'".format(kw))
                passed = False
    
    top_pop = results[0].get('popularity', 0) or 0
    if top_pop > 10:
        print("  [PASS] POPULAR: top pop={:.0f}".format(top_pop))
    
    if passed: PASS += 1
    else: FAIL += 1

# === DIRECTOR SEARCHES (KEY TEST) ===
test("Christopher Nolan movies", "movies",
     expected_titles=["Oppenheimer"],
     expected_keywords=["nolan"],
     entities={"query": "Christopher Nolan movies"},
     label="Christopher Nolan -> Interstellar, Dark Knight, Oppenheimer")

test("Steven Spielberg movies", "movies",
     expected_keywords=["spielberg"],
     entities={"query": "Steven Spielberg movies"},
     label="Steven Spielberg -> Jurassic Park, Schindler's List")

test("Quentin Tarantino movies", "movies",
     expected_keywords=["tarantino"],
     entities={"query": "Quentin Tarantino movies"},
     label="Quentin Tarantino -> Pulp Fiction, Django")

test("Rajkumar Hirani movies", "movies",
     expected_keywords=["hirani"],
     entities={"query": "Rajkumar Hirani movies"},
     label="Rajkumar Hirani -> 3 Idiots, PK")

test("S.S. Rajamouli movies", "movies",
     expected_keywords=["rajamouli"],
     entities={"query": "S.S. Rajamouli movies"},
     label="S.S. Rajamouli -> RRR, Baahubali")

# === GENRE ACCURACY ===
test("thriller movies", "movies",
     expected_genre="thriller",
     entities={"query": "thriller movies", "genre": "thriller"},
     label="Thriller Movies (genre accuracy)")

test("sci-fi space adventure", "movies",
     expected_genre="science fiction",
     entities={"query": "sci-fi space adventure", "genre": "science fiction"},
     label="Sci-Fi Space Adventure")

# === SONGS ===
test("happy pop dance songs", "songs",
     expected_genre="pop",
     entities={"query": "happy pop dance songs", "genre": "pop", "mood": "happy"},
     label="Happy Pop Songs")

test("Arijit Singh sad songs", "songs",
     expected_keywords=["arijit"],
     entities={"query": "Arijit Singh sad songs", "mood": "sad"},
     label="Arijit Singh Sad Songs")

# === TV ===
test("crime detective thriller series", "tv_shows",
     expected_genre="crime",
     entities={"query": "crime detective thriller series", "genre": "crime"},
     label="Crime Detective TV")

# === SUMMARY ===
total = PASS + FAIL + ERROR
print("\n" + "="*65)
print("FINAL VERIFICATION RESULTS")
print("="*65)
print("  PASSED: {}".format(PASS))
print("  FAILED: {}".format(FAIL))
print("  ERROR:  {}".format(ERROR))
print("  Total:  {}".format(total))
if PASS + FAIL > 0:
    print("  Pass Rate: {:.0f}%".format(100*PASS/(PASS+FAIL)))
print("="*65)
