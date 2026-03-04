import pandas as pd

INPUT_PARQUET = "core_movies_enriched.parquet"
OUTPUT_PARQUET = "core_movies_for_embedding.parquet"

df = pd.read_parquet(INPUT_PARQUET)

def build_embedding_text(row):
    parts = [
        f"Title: {row['title']}",
        f"Overview: {row['description']}",
        f"Genres: {row.get('genres', '')}",
        f"Keywords: {row.get('keywords', '')}",
        f"Director: {row.get('director', '')}",
        f"Cast: {row.get('top_cast', '')}"
    ]
    return " | ".join(p for p in parts if p)

df["embedding_text"] = df.apply(build_embedding_text, axis=1)

df.to_parquet(OUTPUT_PARQUET, index=False)

print("Saved:", OUTPUT_PARQUET)
print("Sample embedding text:\n")
print(df["embedding_text"].iloc[0])
