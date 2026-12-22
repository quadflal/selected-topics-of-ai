"""
Extracts the movie posters from a Parquet file of the Hugging Face dataset
"lavinal712/tmdb-poster" (movie/ folder).

Expected layout:
    extract_posters.py
    data/
        train-00000-of-00022.parquet

Output:
    data/images/<id>.jpg
    data/posters.csv   (id, title, file_name, path, genres + all other
                        metadata columns of the Parquet file)

Requirements:
    pip install pandas pyarrow pillow

Posters from TMDB (https://www.themoviedb.org). This product uses the TMDB API
but is not endorsed or certified by TMDB.
"""

import io
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

PARQUET_FILE = "train-00000-of-00022.parquet"

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
IMAGES_DIR = DATA_DIR / "images"
CSV_PATH = DATA_DIR / "posters.csv"

TMDB_GENRES = {
    28: "Action", 12: "Adventure", 16: "Animation", 35: "Comedy", 80: "Crime",
    99: "Documentary", 18: "Drama", 10751: "Family", 14: "Fantasy", 36: "History",
    27: "Horror", 10402: "Music", 9648: "Mystery", 10749: "Romance",
    878: "Science Fiction", 10770: "TV Movie", 53: "Thriller", 10752: "War",
    37: "Western",
}


def image_bytes(value):
    """Returns the raw image bytes from a Parquet image cell, or None."""
    if isinstance(value, dict):
        return value.get("bytes")
    if isinstance(value, (bytes, bytearray)):
        return bytes(value)
    return None


def find_poster_column(df):
    """Finds the image column that holds the poster (portrait format)."""
    candidates = []
    for col in df.columns:
        sample = df[col].dropna()
        if sample.empty or image_bytes(sample.iloc[0]) is None:
            continue
        portrait = 0
        checked = 0
        for value in sample.head(20):
            data = image_bytes(value)
            if not data:
                continue
            try:
                w, h = Image.open(io.BytesIO(data)).size
            except Exception:
                continue
            checked += 1
            portrait += h > w
        if checked:
            candidates.append((portrait / checked, col))

    if not candidates:
        raise SystemExit(f"No image column found. Columns: {list(df.columns)}")
    candidates.sort(reverse=True)
    ratio, col = candidates[0]
    print(f"Image columns: {[c for _, c in candidates]} -> using '{col}' "
          f"({ratio:.0%} portrait format)")
    return col


def image_columns(df):
    """All columns that contain image data (poster and backdrop)."""
    cols = []
    for col in df.columns:
        sample = df[col].dropna()
        if not sample.empty and image_bytes(sample.iloc[0]) is not None:
            cols.append(col)
    return cols


def to_csv_value(value):
    """Turns lists/arrays (e.g. genre_ids) into 'a|b|c' so they fit in one CSV cell."""
    if isinstance(value, (list, tuple, np.ndarray)):
        return "|".join(str(v) for v in value)
    return value


def genre_names(ids):
    if ids is None:
        return []
    return [TMDB_GENRES[int(g)] for g in ids if int(g) in TMDB_GENRES]


def main():
    parquet_path = DATA_DIR / PARQUET_FILE
    if not parquet_path.exists():
        raise SystemExit(f"Parquet file not found: {parquet_path}")

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Reading {parquet_path} ...")
    df = pd.read_parquet(parquet_path)
    print(f"{len(df)} rows")
    poster_col = find_poster_column(df)
    img_cols = image_columns(df)
    meta_cols = [c for c in df.columns if c not in img_cols]

    rows, skipped = [], 0
    for _, r in df.iterrows():
        data = image_bytes(r[poster_col])
        if not data:
            skipped += 1
            continue

        file_name = f"{r['id']}.jpg"
        image_path = IMAGES_DIR / file_name

        try:
            img = Image.open(io.BytesIO(data)).convert("RGB")
        except Exception:
            skipped += 1
            continue
        img.save(image_path, "JPEG", quality=95)

        row = {
            "file_name": file_name,
            "path": image_path.relative_to(ROOT).as_posix(),
            "genres": "|".join(genre_names(r.get("genre_ids"))),
        }
        row.update({c: to_csv_value(r[c]) for c in meta_cols})
        rows.append(row)

    out = pd.DataFrame(rows).drop_duplicates(subset="id")
    first = ["id", "title", "file_name", "path", "genres"]
    out = out[[c for c in first if c in out] + [c for c in out if c not in first]]
    out.to_csv(CSV_PATH, index=False)
    print(f"Skipped {skipped} rows (no/invalid image)")
    print(f"Done: {len(out)} posters in '{IMAGES_DIR.relative_to(ROOT)}/', "
          f"CSV written to '{CSV_PATH.relative_to(ROOT)}'")


if __name__ == "__main__":
    main()