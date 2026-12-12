from html import escape

import requests
import streamlit as st

API_BASE = "http://127.0.0.1:8000"
COLS = 6
CATEGORIES = {
    "Trending": "trending",
    "Popular": "popular",
    "Top rated": "top_rated",
    "Recent": "now_playing",
    "Latest": "upcoming",
}

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Figtree:wght@400;500;600&family=Syne:wght@700;800&display=swap');
.stApp { background: #1C1424; color: #F3EEF7; }
.stApp, .stApp p, .stApp button, .stApp input { font-family: 'Figtree', sans-serif; }
.stApp h1, .stApp h2, .stApp h3 { font-family: 'Syne', sans-serif; letter-spacing: -0.01em; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1280px; padding-top: 3rem; }
.poster { aspect-ratio: 2 / 3; width: 100%; object-fit: cover; border-radius: 10px;
          background: #2A1F36; display: flex; align-items: center; justify-content: center;
          color: #A99BB8; text-align: center; }
.name { font-weight: 600; margin-top: .5rem; white-space: nowrap; overflow: hidden;
        text-overflow: ellipsis; }
.meta { color: #A99BB8; font-size: .88rem; margin-bottom: .4rem; }
.stButton button { width: 100%; border-radius: 8px; border: 1px solid #4A3A5C;
                   background: transparent; margin-bottom: 1.2rem; }
.stButton button:hover { background: #F2B84B; border-color: #F2B84B; }
.stButton button:hover p { color: #1C1424; }
.stTextInput input { padding: .8rem 1rem; }
.chip { display: inline-block; background: #2A1F36; border-radius: 99px;
        padding: .25rem .8rem; margin: 0 .4rem .4rem 0; font-size: .9rem; }
.overview { font-size: 1.08rem; line-height: 1.7; max-width: 65ch; margin-top: 1rem; }
</style>
""",
    unsafe_allow_html=True,
)


# ---------- helpers ----------
@st.cache_data(ttl=300, show_spinner=False)
def fetch(path: str, params: dict | None = None):
    # errors raise, so only successful replies are cached
    r = requests.get(f"{API_BASE}{path}", params=params, timeout=30)
    r.raise_for_status()
    return r.json()


def api(path: str, params: dict | None = None):
    try:
        with st.spinner("Loading movies..."):
            return fetch(path, params)
    except requests.ConnectionError:
        st.error("The server isn't running. Start uvicorn, then refresh this page.")
    except requests.RequestException as e:
        st.error(f"Couldn't load this section ({type(e).__name__}). Check the uvicorn terminal.")
    return None


def open_movie(movie_id: int):
    st.query_params["id"] = str(movie_id)


def go_home():
    st.query_params.clear()


def poster(url, title):
    if url:
        return f"<img class='poster' src='{escape(url)}' alt='{escape(title)}'>"
    return f"<div class='poster'>{escape(title)}</div>"


def grid(cards, key: str):
    if not cards:
        st.info("No movies found. Try a different title.")
        return
    for start in range(0, len(cards), COLS):
        for col, m in zip(st.columns(COLS), cards[start : start + COLS]):
            title = m.get("title") or "Untitled"
            meta = (m.get("release_date") or "")[:4]
            if m.get("vote_average"):
                meta += f"&nbsp;&nbsp;★ {m['vote_average']:.1f}"
            with col:
                st.markdown(
                    poster(m.get("poster_url"), title)
                    + f"<div class='name' title='{escape(title)}'>{escape(title)}</div>"
                    + f"<div class='meta'>{meta or '&nbsp;'}</div>",
                    unsafe_allow_html=True,
                )
                st.button("View details", key=f"{key}_{start}_{m['tmdb_id']}",
                          on_click=open_movie, args=(m["tmdb_id"],))


# ---------- pages ----------
def home():
    st.title("Find your next movie")
    query = st.text_input(
        "Search", placeholder="Search by title, then press Enter", label_visibility="collapsed"
    ).strip()

    if query:
        results = api("/tmdb/search", {"query": query})
        if results is not None:
            st.subheader(f"Results for “{query}”")
            grid(results, "search")
        return

    label = st.radio("Category", list(CATEGORIES), horizontal=True, label_visibility="collapsed")
    cards = api("/home", {"category": CATEGORIES[label], "limit": 24})
    if cards is not None:
        grid(cards, "home")


def details(movie_id: int):
    st.button("← Back to home", on_click=go_home)
    movie = api(f"/movie/id/{movie_id}")
    if not movie:
        return

    title = movie.get("title", "")
    left, right = st.columns([1, 2.6], gap="large")
    with left:
        st.markdown(poster(movie.get("poster_url"), title), unsafe_allow_html=True)
    with right:
        st.title(title)
        chips = [(movie.get("release_date") or "")[:4]] + [g["name"] for g in movie.get("genres", [])]
        st.markdown(
            "".join(f"<span class='chip'>{escape(c)}</span>" for c in chips if c)
            + f"<div class='overview'>{escape(movie.get('overview') or 'No overview available.')}</div>",
            unsafe_allow_html=True,
        )

    bundle = api("/movie/search", {"query": title, "tfidf_top_n": 12, "genre_limit": 12})
    if not bundle:
        return
    similar = [x["tmdb"] for x in bundle.get("tfidf_recommendations", []) if x.get("tmdb")]
    if similar:
        st.subheader("Similar movies")
        grid(similar, "similar")
    st.subheader("More in this genre")
    grid(bundle.get("genre_recommendations", []), "genre")


movie_id = st.query_params.get("id", "")
if movie_id.isdigit():
    details(int(movie_id))
else:
    home()
