import asyncio
import difflib
import os
import pickle
import re
from typing import Optional, List, Dict, Any, Tuple

import numpy as np
import pandas as pd
import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv


# =========================
# ENV
# =========================
load_dotenv()
OMDB_API_KEY = os.getenv("OMDB_API_KEY")
OMDB_BASE = "https://www.omdbapi.com/"

if not OMDB_API_KEY:
    raise RuntimeError("OMDB_API_KEY missing. Put it in .env as OMDB_API_KEY=xxxx")


# =========================
# FASTAPI APP
# =========================
app = FastAPI(title="Movie Recommender API", version="3.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # for local streamlit
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================
# PICKLE GLOBALS
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DF_PATH = os.path.join(BASE_DIR, "df.pkl")
INDICES_PATH = os.path.join(BASE_DIR, "indices.pkl")
TFIDF_MATRIX_PATH = os.path.join(BASE_DIR, "tfidf_matrix.pkl")
TFIDF_PATH = os.path.join(BASE_DIR, "tfidf.pkl")
METADATA_PATH = os.path.join(BASE_DIR, "movies_metadata.csv")

df: Optional[pd.DataFrame] = None
indices_obj: Any = None
tfidf_matrix: Any = None
tfidf_obj: Any = None

TITLE_TO_IDX: Optional[Dict[str, int]] = None
catalog: Optional[pd.DataFrame] = None


# =========================
# MODELS
# =========================
class TMDBMovieCard(BaseModel):
    tmdb_id: int
    title: str
    poster_url: Optional[str] = None
    release_date: Optional[str] = None
    vote_average: Optional[float] = None


class TMDBMovieDetails(BaseModel):
    tmdb_id: int
    title: str
    overview: Optional[str] = None
    release_date: Optional[str] = None
    poster_url: Optional[str] = None
    backdrop_url: Optional[str] = None
    genres: List[dict] = []


class TFIDFRecItem(BaseModel):
    title: str
    score: float
    tmdb: Optional[TMDBMovieCard] = None


class SearchBundleResponse(BaseModel):
    query: str
    movie_details: TMDBMovieDetails
    tfidf_recommendations: List[TFIDFRecItem]
    genre_recommendations: List[TMDBMovieCard]


# =========================
# UTILS
# =========================
def _norm_title(t: str) -> str:
    return str(t).strip().lower()


# OMDb ids look like "tt0133093". The frontend expects an integer id,
# so we pass the digits around and add the "tt" back when calling OMDb.
def to_int_id(imdb_id: str) -> int:
    return int(imdb_id[2:])


def to_imdb_id(movie_id: int) -> str:
    return f"tt{movie_id:07d}"


def clean(value: Optional[str]) -> Optional[str]:
    return None if value in (None, "", "N/A") else value


_omdb_cache: Dict[Tuple, Dict[str, Any]] = {}


async def omdb_get(params: Dict[str, Any]) -> Dict[str, Any]:
    """Cached OMDb GET (saves the 1,000/day free limit)."""
    key = tuple(sorted(params.items()))
    if key in _omdb_cache:
        return _omdb_cache[key]

    try:
        async with httpx.AsyncClient(timeout=10) as client:
            r = await client.get(OMDB_BASE, params={**params, "apikey": OMDB_API_KEY})
        data = r.json()
    except (httpx.RequestError, ValueError) as e:
        # type name only: the full message can contain the API key
        raise HTTPException(status_code=502, detail=f"OMDb request error: {type(e).__name__}")

    if data.get("Response") == "False":
        error = data.get("Error", "Unknown error")
        if error not in {"Movie not found!", "Too many results.", "Incorrect IMDb ID."}:
            raise HTTPException(status_code=502, detail=f"OMDb error: {error}")

    _omdb_cache[key] = data
    return data


def card_from_omdb(m: Dict[str, Any]) -> TMDBMovieCard:
    rating = clean(m.get("imdbRating"))
    return TMDBMovieCard(
        tmdb_id=to_int_id(m["imdbID"]),
        title=m.get("Title") or "",
        poster_url=clean(m.get("Poster")),
        release_date=(m.get("Year") or "")[:4],
        vote_average=float(rating) if rating else None,
    )


async def card_for_row(row: Dict[str, Any]) -> TMDBMovieCard:
    """Card for a dataset movie; OMDb only supplies the poster."""
    poster = None
    try:
        data = await omdb_get({"i": row["imdb_id"]})
        poster = clean(data.get("Poster"))
    except HTTPException:
        pass  # still show the title if OMDb is down or the limit is reached
    return TMDBMovieCard(
        tmdb_id=to_int_id(row["imdb_id"]),
        title=row["title"],
        poster_url=poster,
        release_date=row["release_date"],
        vote_average=row["vote_average"],
    )


async def cards_for_frame(frame: pd.DataFrame) -> List[TMDBMovieCard]:
    rows = frame.to_dict("records")
    return list(await asyncio.gather(*(card_for_row(r) for r in rows)))


def load_catalog() -> pd.DataFrame:
    """movies_metadata.csv powers the home feed and genre recommendations."""
    cols = ["imdb_id", "title", "genres", "popularity", "vote_count", "vote_average", "release_date"]
    m = pd.read_csv(METADATA_PATH, usecols=cols, low_memory=False)
    m = m[m["imdb_id"].astype(str).str.match(r"^tt\d+$") & m["title"].notna()].copy()
    for c in ["popularity", "vote_count", "vote_average"]:
        m[c] = pd.to_numeric(m[c], errors="coerce").fillna(0)
    m["release_date"] = m["release_date"].fillna("")
    m["genres"] = m["genres"].fillna("[]")
    m = m.drop_duplicates("imdb_id")
    m["search_key"] = m["title"].map(search_key)
    return m


def search_key(text: str) -> str:
    """'Spider-Man' and 'spider man' both become 'spiderman'."""
    return re.sub(r"[\W_]+", "", str(text).lower())


def local_search(query: str, limit: int = 12) -> pd.DataFrame:
    """Partial-word search over the dataset, with a typo-tolerant fallback."""
    key = search_key(query)
    if not key:
        return catalog.iloc[0:0]

    hits = catalog[catalog["search_key"].str.contains(key, regex=False)]
    if hits.empty:
        close = difflib.get_close_matches(key, catalog["search_key"].unique(), n=limit, cutoff=0.75)
        hits = catalog[catalog["search_key"].isin(close)]

    # exact title first, then titles starting with the query, then by popularity
    rank = hits["search_key"].map(lambda k: 0 if k == key else 1 if k.startswith(key) else 2)
    return hits.assign(rank=rank).sort_values(["rank", "vote_count"], ascending=[True, False]).head(limit)


def genre_frame(genre: str, exclude_id: int, limit: int) -> pd.DataFrame:
    genre = {"Sci-Fi": "Science Fiction"}.get(genre, genre)
    m = catalog[catalog["genres"].str.contains(f"'{genre}'", regex=False)]
    m = m[m["imdb_id"] != to_imdb_id(exclude_id)]
    return m.nlargest(limit, "vote_count")


async def movie_details(movie_id: int) -> TMDBMovieDetails:
    data = await omdb_get({"i": to_imdb_id(movie_id), "plot": "full"})
    if data.get("Response") == "False":
        raise HTTPException(status_code=404, detail="Movie not found")

    released = clean(data.get("Released"))
    if released:
        released = pd.to_datetime(released).strftime("%Y-%m-%d")

    genres = clean(data.get("Genre"))
    return TMDBMovieDetails(
        tmdb_id=movie_id,
        title=data.get("Title") or "",
        overview=clean(data.get("Plot")),
        release_date=released or clean(data.get("Year")),
        poster_url=clean(data.get("Poster")),
        backdrop_url=None,  # OMDb has no backdrops
        genres=[{"name": g.strip()} for g in genres.split(",")] if genres else [],
    )


async def omdb_search_movies(query: str, page: int = 1) -> List[TMDBMovieCard]:
    data = await omdb_get({"s": query.strip(), "type": "movie", "page": page})
    return [card_from_omdb(m) for m in data.get("Search", [])]


async def omdb_best_match(query: str) -> Optional[TMDBMovieCard]:
    """Exact title first, then keyword search."""
    data = await omdb_get({"t": query.strip(), "type": "movie"})
    if data.get("Response") != "False":
        return card_from_omdb(data)
    results = await omdb_search_movies(query)
    return results[0] if results else None


# =========================
# TF-IDF Helpers
# =========================
def build_title_to_idx_map(indices: Any) -> Dict[str, int]:
    """
    indices.pkl can be:
    - dict(title -> index)
    - pandas Series (index=title, value=index)
    We normalize into TITLE_TO_IDX.
    """
    title_to_idx: Dict[str, int] = {}

    if isinstance(indices, dict):
        for k, v in indices.items():
            title_to_idx[_norm_title(k)] = int(v)
        return title_to_idx

    # pandas Series or similar mapping
    try:
        for k, v in indices.items():
            title_to_idx[_norm_title(k)] = int(v)
        return title_to_idx
    except Exception:
        # last resort: if it's a list-like etc.
        raise RuntimeError(
            "indices.pkl must be dict or pandas Series-like (with .items())"
        )


def get_local_idx_by_title(title: str) -> int:
    global TITLE_TO_IDX
    if TITLE_TO_IDX is None:
        raise HTTPException(status_code=500, detail="TF-IDF index map not initialized")
    key = _norm_title(title)
    if key in TITLE_TO_IDX:
        return int(TITLE_TO_IDX[key])
    raise HTTPException(
        status_code=404, detail=f"Title not found in local dataset: '{title}'"
    )


def tfidf_recommend_titles(
    query_title: str, top_n: int = 10
) -> List[Tuple[str, float]]:
    """
    Returns list of (title, score) from local df using cosine similarity on TF-IDF matrix.
    Safe against missing columns/rows.
    """
    global df, tfidf_matrix
    if df is None or tfidf_matrix is None:
        raise HTTPException(status_code=500, detail="TF-IDF resources not loaded")

    idx = get_local_idx_by_title(query_title)

    # query vector
    qv = tfidf_matrix[idx]
    scores = (tfidf_matrix @ qv.T).toarray().ravel()

    # sort descending
    order = np.argsort(-scores)

    out: List[Tuple[str, float]] = []
    for i in order:
        if int(i) == int(idx):
            continue
        try:
            title_i = str(df.iloc[int(i)]["title"])
        except Exception:
            continue
        out.append((title_i, float(scores[int(i)])))
        if len(out) >= top_n:
            break
    return out


async def attach_tmdb_card_by_title(title: str) -> Optional[TMDBMovieCard]:
    """
    Fetches a poster for a local title.
    If not found, returns None (never crashes the endpoint).
    """
    try:
        return await omdb_best_match(title)
    except Exception:
        return None


# =========================
# STARTUP: LOAD PICKLES
# =========================
@app.on_event("startup")
def load_pickles():
    global df, indices_obj, tfidf_matrix, tfidf_obj, TITLE_TO_IDX, catalog

    # Load df
    with open(DF_PATH, "rb") as f:
        df = pickle.load(f)

    # Load indices
    with open(INDICES_PATH, "rb") as f:
        indices_obj = pickle.load(f)

    # Load TF-IDF matrix (usually scipy sparse)
    with open(TFIDF_MATRIX_PATH, "rb") as f:
        tfidf_matrix = pickle.load(f)

    # Load tfidf vectorizer (optional, not used directly here)
    with open(TFIDF_PATH, "rb") as f:
        tfidf_obj = pickle.load(f)

    # Build normalized map
    TITLE_TO_IDX = build_title_to_idx_map(indices_obj)

    catalog = load_catalog()

    # sanity
    if df is None or "title" not in df.columns:
        raise RuntimeError("df.pkl must contain a DataFrame with a 'title' column")


# =========================
# ROUTES
# =========================
@app.get("/health")
def health():
    return {"status": "ok"}


# ---------- HOME FEED (local dataset) ----------
@app.get("/home", response_model=List[TMDBMovieCard])
async def home(
    category: str = Query("popular"),
    limit: int = Query(24, ge=1, le=50),
):
    """
    Home feed built from movies_metadata.csv (OMDb has no feeds).
    now_playing / upcoming = latest releases in the dataset.
    """
    if category == "trending":
        top = catalog.nlargest(limit, "popularity")
    elif category == "popular":
        top = catalog.nlargest(limit, "vote_count")
    elif category == "top_rated":
        top = catalog[catalog["vote_count"] >= 1000].nlargest(limit, "vote_average")
    elif category in {"now_playing", "upcoming"}:
        newest = catalog[catalog["vote_count"] >= 50].sort_values(
            "release_date", ascending=False
        )
        start = limit if category == "now_playing" else 0
        top = newest.iloc[start : start + limit]
    else:
        raise HTTPException(status_code=400, detail="Invalid category")

    return await cards_for_frame(top)


# ---------- KEYWORD SEARCH (route name kept so app.py needs no change) ----------
@app.get("/tmdb/search", response_model=List[TMDBMovieCard])
async def keyword_search(
    query: str = Query(..., min_length=1),
    page: int = Query(1, ge=1, le=10),
):
    hits = local_search(query)
    if not hits.empty:
        return await cards_for_frame(hits)
    # not in the dataset: ask OMDb
    return await omdb_search_movies(query=query, page=page)


# ---------- MOVIE DETAILS (SAFE ROUTE) ----------
@app.get("/movie/id/{tmdb_id}", response_model=TMDBMovieDetails)
async def movie_details_route(tmdb_id: int):
    return await movie_details(tmdb_id)


# ---------- GENRE RECOMMENDATIONS ----------
@app.get("/recommend/genre", response_model=List[TMDBMovieCard])
async def recommend_genre(
    tmdb_id: int = Query(...),
    limit: int = Query(18, ge=1, le=50),
):
    """Popular dataset movies sharing the selected movie's first genre."""
    details = await movie_details(tmdb_id)
    if not details.genres:
        return []
    return await cards_for_frame(genre_frame(details.genres[0]["name"], tmdb_id, limit))


# ---------- TF-IDF ONLY (debug/useful) ----------
@app.get("/recommend/tfidf")
async def recommend_tfidf(
    title: str = Query(..., min_length=1),
    top_n: int = Query(10, ge=1, le=50),
):
    recs = tfidf_recommend_titles(title, top_n=top_n)
    return [{"title": t, "score": s} for t, s in recs]


# ---------- BUNDLE: Details + TF-IDF recs + Genre recs ----------
@app.get("/movie/search", response_model=SearchBundleResponse)
async def search_bundle(
    query: str = Query(..., min_length=1),
    tfidf_top_n: int = Query(12, ge=1, le=30),
    genre_limit: int = Query(12, ge=1, le=30),
):
    """
    This endpoint is for when you have a selected movie and want:
      - movie details
      - TF-IDF recommendations (local) + posters
      - Genre recommendations (TMDB) + posters

    NOTE:
    - It selects the BEST match from TMDB for the given query.
    - If you want MULTIPLE matches, use /tmdb/search
    """
    best = await omdb_best_match(query)
    if not best:
        raise HTTPException(
            status_code=404, detail=f"No movie found for query: {query}"
        )

    details = await movie_details(best.tmdb_id)

    # 1) TF-IDF recommendations (never crash endpoint)
    tfidf_items: List[TFIDFRecItem] = []

    recs: List[Tuple[str, float]] = []
    try:
        # try local dataset by TMDB title
        recs = tfidf_recommend_titles(details.title, top_n=tfidf_top_n)
    except Exception:
        # fallback to user query
        try:
            recs = tfidf_recommend_titles(query, top_n=tfidf_top_n)
        except Exception:
            recs = []

    cards = await asyncio.gather(*(attach_tmdb_card_by_title(t) for t, _ in recs))
    for (title, score), card in zip(recs, cards):
        tfidf_items.append(TFIDFRecItem(title=title, score=score, tmdb=card))

    # 2) Genre recommendations (local dataset, first genre)
    genre_recs: List[TMDBMovieCard] = []
    if details.genres:
        genre_recs = await cards_for_frame(
            genre_frame(details.genres[0]["name"], details.tmdb_id, genre_limit)
        )

    return SearchBundleResponse(
        query=query,
        movie_details=details,
        tfidf_recommendations=tfidf_items,
        genre_recommendations=genre_recs,
    )
