"""
End-to-End Pipeline Orchestrator.

Single command to run the full ML pipeline:
    python pipeline/orchestrator.py --full          # Full pipeline
    python pipeline/orchestrator.py --collect       # Step 1: Collect data
    python pipeline/orchestrator.py --embed         # Step 2: Generate embeddings
    python pipeline/orchestrator.py --index         # Step 3: Index to ChromaDB
    python pipeline/orchestrator.py --evaluate      # Step 4: Evaluate system
    python pipeline/orchestrator.py --serve         # Step 5: Start Flask server
"""

import sys
import os
import time
import argparse
import subprocess

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import Settings


class PipelineOrchestrator:
    """Orchestrates the full ML recommendation pipeline."""
    
    def __init__(self):
        self.settings = Settings()
        self.project_root = self.settings.PROJECT_ROOT
        self.steps_completed = []
        self.steps_failed = []
    
    def run_full_pipeline(self):
        """Run all pipeline steps in order."""
        print("=" * 60)
        print("🚀 FULL PIPELINE EXECUTION")
        print("=" * 60)
        
        start = time.time()
        
        steps = [
            ("1. Data Collection", self.step_collect),
            ("2. Embedding Generation", self.step_embed),
            ("3. ChromaDB Indexing", self.step_index),
            ("4. System Evaluation", self.step_evaluate),
            ("5. Validation", self.step_validate),
        ]
        
        for name, step_fn in steps:
            print(f"\n{'─' * 50}")
            print(f"▶ {name}")
            print(f"{'─' * 50}")
            
            try:
                success = step_fn()
                if success:
                    self.steps_completed.append(name)
                    print(f"  ✅ {name} — DONE")
                else:
                    self.steps_failed.append(name)
                    print(f"  ⚠️  {name} — SKIPPED (non-critical)")
            except Exception as e:
                self.steps_failed.append(name)
                print(f"  ❌ {name} — FAILED: {e}")
        
        elapsed = time.time() - start
        
        print(f"\n{'=' * 60}")
        print(f"📋 PIPELINE SUMMARY")
        print(f"{'=' * 60}")
        print(f"  Time: {elapsed:.1f}s")
        print(f"  Completed: {len(self.steps_completed)}/{len(steps)}")
        if self.steps_failed:
            print(f"  Failed/Skipped: {', '.join(self.steps_failed)}")
        print(f"{'=' * 60}")
    
    # ================================================================
    # PIPELINE STEPS
    # ================================================================
    
    def step_collect(self) -> bool:
        """Step 1: Collect data from TMDB API."""
        script = os.path.join(self.project_root, "scripts", "collect_indian_data.py")
        
        if not os.path.exists(script):
            print("  ⚠ Collection script not found, skipping")
            return False
        
        print("  Collecting Indian movies and TV shows from TMDB...")
        try:
            result = subprocess.run(
                [sys.executable, script, "--step", "1"],
                cwd=self.project_root,
                timeout=600,  # 10 min max
                capture_output=True,
                text=True
            )
            
            if result.returncode == 0:
                print("  ✓ Data collection completed")
                return True
            else:
                print(f"  ⚠ Collection returned code {result.returncode}")
                if result.stderr:
                    print(f"    {result.stderr[:200]}")
                return False
        except subprocess.TimeoutExpired:
            print("  ⚠ Collection timed out (10 min limit) — TMDB API may be slow")
            return False
    
    def step_embed(self) -> bool:
        """Step 2: Generate embeddings for all data."""
        print("  Generating embeddings...")
        
        try:
            from sentence_transformers import SentenceTransformer
            import pandas as pd
            import numpy as np
            
            model = SentenceTransformer(self.settings.EMBEDDING_MODEL)
            
            datasets = [
                ("Movies", self.settings.MOVIES_CSV, self.settings.MOVIES_EMBEDDINGS),
                ("TV Shows", self.settings.TV_CSV, self.settings.TV_EMBEDDINGS),
            ]
            
            for name, csv_path, emb_path in datasets:
                if not os.path.exists(csv_path):
                    print(f"    ⚠ {name} CSV not found, skipping")
                    continue
                
                if os.path.exists(emb_path):
                    print(f"    ✓ {name} embeddings already exist")
                    continue
                
                print(f"    Generating {name} embeddings...")
                df = pd.read_csv(csv_path)
                
                # Build text for embedding
                texts = []
                for _, row in df.iterrows():
                    parts = [str(row.get('title', ''))]
                    if 'overview' in row and pd.notna(row['overview']):
                        parts.append(str(row['overview']))
                    if 'genres' in row and pd.notna(row['genres']):
                        parts.append(str(row['genres']))
                    texts.append(" ".join(parts))
                
                embeddings = model.encode(texts, show_progress_bar=True, batch_size=64)
                np.save(emb_path, embeddings)
                print(f"    ✓ {name}: {len(embeddings)} embeddings saved")
            
            return True
            
        except ImportError as e:
            print(f"  ⚠ Missing dependency: {e}")
            return False
    
    def step_index(self) -> bool:
        """Step 3: Index data into ChromaDB."""
        print("  Indexing into ChromaDB...")
        
        try:
            from database.vector_store import VectorDB
            import pandas as pd
            import numpy as np
            
            db = VectorDB(self.settings.CHROMADB_PATH)
            
            datasets = [
                ("movies", self.settings.MOVIES_CSV, self.settings.MOVIES_EMBEDDINGS),
                ("tv_shows", self.settings.TV_CSV, self.settings.TV_EMBEDDINGS),
            ]
            
            for coll_name, csv_path, emb_path in datasets:
                if not os.path.exists(csv_path) or not os.path.exists(emb_path):
                    print(f"    ⚠ {coll_name} data not available, skipping")
                    continue
                
                count = db.get_collection_count(coll_name)
                if count > 0:
                    print(f"    ✓ {coll_name}: already has {count} items")
                    continue
                
                print(f"    Indexing {coll_name}...")
                df = pd.read_csv(csv_path)
                embeddings = np.load(emb_path)
                
                # Process in batches
                batch_size = 500
                for i in range(0, len(df), batch_size):
                    batch_df = df.iloc[i:i+batch_size]
                    batch_emb = embeddings[i:i+batch_size]
                    
                    ids = [f"{coll_name}_{j}" for j in range(i, i + len(batch_df))]
                    documents = batch_df.apply(
                        lambda row: f"{row.get('title', '')} {row.get('overview', '')} {row.get('genres', '')}",
                        axis=1
                    ).tolist()
                    
                    metadatas = batch_df.to_dict('records')
                    # Ensure metadata values are strings, ints, or floats
                    clean_meta = []
                    for m in metadatas:
                        clean = {}
                        for k, v in m.items():
                            if v is not None and str(v) != 'nan':
                                if isinstance(v, (int, float)):
                                    clean[k] = v
                                else:
                                    clean[k] = str(v)
                        clean_meta.append(clean)
                    
                    db.add_items(coll_name, ids, documents, batch_emb.tolist(), clean_meta)
                
                final_count = db.get_collection_count(coll_name)
                print(f"    ✓ {coll_name}: indexed {final_count} items")
            
            return True
            
        except Exception as e:
            print(f"  ⚠ Indexing error: {e}")
            return False
    
    def step_evaluate(self) -> bool:
        """Step 4: Run evaluation pipeline."""
        print("  Running evaluation...")
        
        try:
            from evaluation.evaluate_pipeline import run_evaluation
            report = run_evaluation(quick=True)
            
            if report:
                accuracy = report.get("intent", {}).get("accuracy", 0)
                print(f"\n  Evaluation complete — Intent accuracy: {accuracy:.1%}")
                return True
            
            return False
        except Exception as e:
            print(f"  ⚠ Evaluation error: {e}")
            return False
    
    def step_validate(self) -> bool:
        """Step 5: Validate system health."""
        print("  Validating system health...")
        
        issues = self.settings.validate()
        if issues:
            for issue in issues:
                print(f"    ⚠ {issue}")
        
        # Check ChromaDB
        try:
            from database.vector_store import get_vector_db
            db = get_vector_db(self.settings.CHROMADB_PATH)
            
            for coll in ["movies", "tv_shows", "songs"]:
                count = db.get_collection_count(coll)
                print(f"    ChromaDB {coll}: {count} items")
        except Exception as e:
            print(f"    ⚠ ChromaDB check failed: {e}")
        
        # Check data files
        for name, path in [
            ("Movies CSV", self.settings.MOVIES_CSV),
            ("TV Shows CSV", self.settings.TV_CSV),
        ]:
            exists = os.path.exists(path)
            print(f"    {name}: {'✓' if exists else '✗'}")
        
        return True
    
    def step_serve(self):
        """Start the Flask server."""
        print("  Starting Flask server...")
        
        chatbot_path = os.path.join(self.project_root, "chatbot", "entertainment_chatbot.py")
        
        if not os.path.exists(chatbot_path):
            print("  ❌ entertainment_chatbot.py not found")
            return False
        
        subprocess.run(
            [sys.executable, chatbot_path],
            cwd=self.project_root
        )
        return True


def main():
    parser = argparse.ArgumentParser(description="ML Pipeline Orchestrator")
    parser.add_argument("--full", action="store_true", help="Run full pipeline")
    parser.add_argument("--collect", action="store_true", help="Step 1: Collect data")
    parser.add_argument("--embed", action="store_true", help="Step 2: Generate embeddings")
    parser.add_argument("--index", action="store_true", help="Step 3: Index to ChromaDB")
    parser.add_argument("--evaluate", action="store_true", help="Step 4: Run evaluation")
    parser.add_argument("--validate", action="store_true", help="Step 5: Validate system")
    parser.add_argument("--serve", action="store_true", help="Start Flask server")
    
    args = parser.parse_args()
    orchestrator = PipelineOrchestrator()
    
    if args.full:
        orchestrator.run_full_pipeline()
    elif args.collect:
        orchestrator.step_collect()
    elif args.embed:
        orchestrator.step_embed()
    elif args.index:
        orchestrator.step_index()
    elif args.evaluate:
        orchestrator.step_evaluate()
    elif args.validate:
        orchestrator.step_validate()
    elif args.serve:
        orchestrator.step_serve()
    else:
        parser.print_help()
        print("\n💡 Example: python pipeline/orchestrator.py --full")


if __name__ == "__main__":
    main()
