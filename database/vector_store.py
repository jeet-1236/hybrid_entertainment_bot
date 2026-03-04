"""
Vector Store using ChromaDB for persistent embedding storage.
Provides fast similarity search without reloading NPY files.
"""

import chromadb
from chromadb.config import Settings
import numpy as np
import os
from typing import List, Dict, Any, Optional


class VectorDB:
    """
    ChromaDB wrapper for managing entertainment embeddings.
    
    Features:
    - Persistent storage on disk
    - Fast similarity search (~10ms for 100k items)
    - Metadata filtering (genre, year, rating)
    """
    
    def __init__(self, persist_directory: str = "data/chromadb"):
        """Initialize ChromaDB with persistent storage."""
        self.persist_directory = persist_directory
        os.makedirs(persist_directory, exist_ok=True)
        
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )
        print(f"[OK] ChromaDB initialized at {persist_directory}")
    
    def get_or_create_collection(self, name: str) -> chromadb.Collection:
        """Get or create a collection."""
        return self.client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"}  # Cosine similarity
        )
    
    def add_items(
        self,
        collection_name: str,
        ids: List[str],
        embeddings: np.ndarray,
        metadatas: List[Dict[str, Any]],
        batch_size: int = 1000
    ):
        """
        Add items to a collection in batches.
        
        Args:
            collection_name: Name of the collection (movies, tv_shows, songs)
            ids: Unique IDs for each item
            embeddings: Numpy array of embeddings (n_items, embedding_dim)
            metadatas: List of metadata dicts for each item
            batch_size: Number of items per batch
        """
        collection = self.get_or_create_collection(collection_name)
        
        # Convert embeddings to list format
        embeddings_list = embeddings.tolist()
        
        # Add in batches
        total = len(ids)
        for i in range(0, total, batch_size):
            end_idx = min(i + batch_size, total)
            
            batch_ids = ids[i:end_idx]
            batch_embeddings = embeddings_list[i:end_idx]
            batch_metadatas = metadatas[i:end_idx]
            
            # Clean metadata (ChromaDB doesn't allow None values)
            cleaned_metadatas = []
            for meta in batch_metadatas:
                cleaned = {}
                for k, v in meta.items():
                    if v is not None:
                        if isinstance(v, (int, float, str, bool)):
                            cleaned[k] = v
                        else:
                            cleaned[k] = str(v)
                cleaned_metadatas.append(cleaned)
            
            collection.add(
                ids=batch_ids,
                embeddings=batch_embeddings,
                metadatas=cleaned_metadatas
            )
            
            print(f"  Added {end_idx}/{total} items to {collection_name}")
        
        print(f"[OK] Added {total} items to collection '{collection_name}'")
    
    def search(
        self,
        collection_name: str,
        query_embedding: np.ndarray,
        top_k: int = 10,
        where: Optional[Dict] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for similar items.
        
        Args:
            collection_name: Name of the collection
            query_embedding: Query embedding vector
            top_k: Number of results to return
            where: Optional metadata filters (e.g., {"year": {"$gte": 2020}})
        
        Returns:
            List of dicts with id, distance, and metadata
        """
        collection = self.get_or_create_collection(collection_name)
        
        results = collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
            where=where
        )
        
        # Format results
        formatted = []
        if results['ids'] and results['ids'][0]:
            for i, id_ in enumerate(results['ids'][0]):
                item = {
                    'id': id_,
                    'score': 1 - results['distances'][0][i],  # Convert distance to similarity
                    **results['metadatas'][0][i]
                }
                formatted.append(item)
        
        return formatted
    
    def get_by_id(self, collection_name: str, id_: str) -> Optional[Dict]:
        """Get a single item by ID."""
        collection = self.get_or_create_collection(collection_name)
        
        results = collection.get(ids=[id_], include=["embeddings", "metadatas"])
        
        if results['ids']:
            return {
                'id': results['ids'][0],
                'embedding': results['embeddings'][0] if results['embeddings'] else None,
                **results['metadatas'][0]
            }
        return None
    
    def get_collection_count(self, collection_name: str) -> int:
        """Get number of items in a collection."""
        collection = self.get_or_create_collection(collection_name)
        return collection.count()
    
    def list_collections(self) -> List[str]:
        """List all collection names."""
        return [c.name for c in self.client.list_collections()]


# Singleton instance
_vector_db = None

def get_vector_db(persist_directory: str = "data/chromadb") -> VectorDB:
    """Get or create the global VectorDB instance."""
    global _vector_db
    if _vector_db is None:
        _vector_db = VectorDB(persist_directory)
    return _vector_db


if __name__ == "__main__":
    # Test the vector store
    db = VectorDB("data/chromadb")
    
    # Create test collection
    test_embeddings = np.random.rand(10, 384).astype(np.float32)
    test_ids = [f"test_{i}" for i in range(10)]
    test_metadatas = [{"title": f"Test Item {i}", "year": 2020 + i % 5} for i in range(10)]
    
    db.add_items("test", test_ids, test_embeddings, test_metadatas)
    
    # Test search
    query = np.random.rand(384).astype(np.float32)
    results = db.search("test", query, top_k=5)
    print("\nSearch results:")
    for r in results:
        print(f"  {r['title']} (score: {r['score']:.3f})")
