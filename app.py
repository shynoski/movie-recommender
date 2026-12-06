import streamlit as st

import sys
import threading
from pathlib import Path
sys.path.append(str(Path(__file__).parent / "src"))
from data import load_data, split_users, popular_enough, DATA_DIR, _read_dat
from knn import ItemKNNRecommender
import pandas as pd
import requests

st.set_page_config(
    page_title="Flick Finder",
    page_icon="🎬",
    layout="wide"
)

#keep movie poster images consistent across cards
st.markdown(
    """
    <style>
    /* Movie posters inside Streamlit image elements */
    [data-testid="stImage"] img {
        aspect-ratio: 2 / 3;
        object-fit: cover;
        width: 100%;
        max-width: 220px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Load MovieLens to TMDB ID mappings
@st.cache_data
def load_links():
    links = pd.read_csv(DATA_DIR / "links.csv")
    return links.set_index("movieId")["tmdbId"].to_dict()


movie_links = load_links()

# Retrieve movie posters from TMDB
@st.cache_data(ttl=86400, show_spinner=False)
def get_poster(movie_id):
    try:
        token = st.secrets["TMDB_TOKEN"]
    except (FileNotFoundError, KeyError):
        return None

    tmdb_id = movie_links.get(movie_id)

    if pd.isna(tmdb_id):
        return None

    url = f"https://api.themoviedb.org/3/movie/{int(tmdb_id)}"

    try:
        response = requests.get(
            url,
            headers={"Authorization": f"Bearer {token}"},
            timeout=10
        )
        response.raise_for_status()

        poster_path = response.json().get("poster_path")

        if poster_path:
            return f"https://image.tmdb.org/t/p/w342{poster_path}"

    except requests.RequestException:
        return None

    return None

# Display posters at a consistent size
def display_poster(movie_id):
    poster = get_poster(movie_id)

    if poster:
        st.image(poster, width="stretch")
    else:
        st.caption("Poster unavailable")

# Recommender loading
# The model takes a while to build, so it loads in a background thread while
# the UI renders right away. The loader is a cache_resource, so it is started
# once per server process and shared by every visitor.
def build_model():
    ratings, movies = load_data()
    train, _, _ = split_users(ratings)
    allowed = popular_enough(train)

    model = ItemKNNRecommender(
        n_neighbors=100,
        sim_power=2
    ).fit(train, allowed)

    catalog = movies[movies.movieId.isin(model.movie_ids)].set_index("movieId")
    title_to_id = {t: int(m) for m, t in catalog.title.items()}

    return model, catalog, title_to_id


class ModelLoader:
    """Builds the recommender in a background thread.
    Check .ready / .error; .result is (model, catalog, title_to_id) once ready."""

    def __init__(self):
        self.result = None
        self.error = None
        self._done = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            self.result = build_model()
        except Exception as exc:  # shown in the UI instead of crashing the page
            self.error = exc
        finally:
            self._done.set()

    @property
    def ready(self):
        return self._done.is_set() and self.error is None


@st.cache_resource(show_spinner=False)
def get_model_loader():
    return ModelLoader()


# Movie titles load in well under a second, so search and the popular picks
# work before the model is ready.
@st.cache_data(show_spinner=False)
def load_movies():
    if (DATA_DIR / "movies.dat").exists():  # ml-1m format
        movies = _read_dat(DATA_DIR / "movies.dat", ["movieId", "title", "genres"])
    else:
        movies = pd.read_csv(DATA_DIR / "movies.csv")
    return movies.set_index("movieId")


loader = get_model_loader()
model_ready = loader.ready

# Every movie title, so marks made before the model loads always have a name.
all_movies = load_movies()

if model_ready:
    # Only movies the model knows about
    model, catalog, title_to_id = loader.result
else:
    model = None
    catalog = all_movies
    title_to_id = {t: int(m) for m, t in catalog.title.items()}


# Shows loading progress and reruns the page once the model is ready, so the
# recommendations button unlocks without the user doing anything.
@st.fragment(run_every=1.0)
def model_status():
    if loader.error is not None:
        st.error(f"The recommender failed to load: {loader.error}")
        if st.button("Try again", key="retry_model"):
            get_model_loader.clear()
            st.rerun()
    elif loader.ready:
        if not model_ready:
            st.rerun(scope="app")
    else:
        st.info("Loading the recommender...")

# Love / like / seen marks
# Each marked movie has a tier, as in the progress report: "love" counts
# double (weight 2), "like" counts once (weight 1), and "seen" (weight 0) only
# keeps the movie out of the results. The weights live in knn.TIER_WEIGHTS;
# the app passes {movieId: tier} straight to model.recommend().
MIN_PICKS = 5   # movies needed before recommendations unlock
N_RECS = 5      # recommendations shown at a time

TIER_LABELS = {"love": "Love", "like": "Like", "seen": "Seen"}
TIER_NAMES = {"love": "Loved", "like": "Liked", "seen": "Seen"}

if "marks" not in st.session_state:
    st.session_state.marks = {}       # {movieId: "love" | "like" | "seen"}, in the order added
if "show_recs" not in st.session_state:
    st.session_state.show_recs = False


def movie_title(movie_id):
    return all_movies.title.get(movie_id, f"Movie {movie_id}")


def movie_genres(movie_id):
    genres = all_movies.genres.get(movie_id, "")
    return genres.replace("|", ", ") if isinstance(genres, str) else ""


def set_mark(movie_id, tier, from_recs=False):
    st.session_state.marks[movie_id] = tier
    if from_recs:
        # Recommendations are recomputed from all marks on every run, so the
        # marked movie drops out and new ones take its place.
        st.toast(f"Marked {movie_title(movie_id)} as {TIER_NAMES[tier].lower()}. "
                 "Your recommendations have been updated.")


def remove_mark(movie_id):
    st.session_state.marks.pop(movie_id, None)


def mark_buttons(movie_id, key_prefix, from_recs=False):
    """Love / Like / Seen buttons for one movie. The current mark is highlighted;
    a ✕ button removes it."""
    current = st.session_state.marks.get(movie_id)
    cols = st.columns(4 if current else 3, gap="small")
    for col, (tier, label) in zip(cols, TIER_LABELS.items()):
        with col:
            st.button(
                label,
                key=f"{key_prefix}_{tier}_{movie_id}",
                type="primary" if current == tier else "secondary",
                on_click=set_mark,
                args=(movie_id, tier, from_recs),
                use_container_width=True,
            )
    if current:
        with cols[3]:
            st.button(
                "✕",
                key=f"{key_prefix}_remove_{movie_id}",
                help="Remove this mark",
                on_click=remove_mark,
                args=(movie_id,),
                use_container_width=True,
            )


def can_recommend(marks):
    """Recommendations need MIN_PICKS marked movies, at least one loved or liked
    (seen movies don't steer the model)."""
    return len(marks) >= MIN_PICKS and any(t in ("love", "like") for t in marks.values())


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
st.title("🎬 FLICK FINDER")
model_status()

st.header("Find your next favorite movie!")
st.write(f"Mark at least {MIN_PICKS} movies to discover what to watch next. "
         "There's no upper limit, and the more you mark, the better the picks.")

st.subheader("Search for a movie")

search_col, empty_col = st.columns([2, 1])

#search bar
with search_col:
    search = st.text_input(
        "Movie title",
        placeholder="Search by movie title...",
        label_visibility="collapsed"
    )

if search.strip():
    #find up to 6 movie titles matching the search
    matches = catalog[
        catalog.title.str.contains(
            search.strip(),
            case=False,
            regex=False
        )
    ].head(6)

    # Display a message if no movies match
    if matches.empty:
        st.caption("No matches. Try a different title.")

    # Display each matching movie with its poster and information
    for movie_id, movie in matches.iterrows():
        movie_id = int(movie_id)

        # Get the poster using the MovieLens movie ID
        poster = get_poster(movie_id)

        # Keep the poster, title, and mark buttons together
        with st.container(border=True):
            image_col, info_col = st.columns([1, 4])

            # Display the movie poster
            with image_col:
                if poster:
                    st.image(poster, width=100)
                else:
                    st.caption("Poster unavailable")

            # Display the movie details and love/like/seen buttons
            with info_col:
                st.markdown(f"**{movie['title']}**")
                st.caption(movie["genres"].replace("|", ", "))
                mark_buttons(movie_id, "search")

st.subheader("Popular Movies others like")
st.caption("Suggested starting points")

#hard coded popular movies to display
popular = [
    ("Forrest Gump (1994)", "Comedy, Drama, Romance"),
    ("Shawshank Redemption, The (1994)", "Crime, Drama"),
    ("Pulp Fiction (1994)", "Comedy, Crime, Drama"),
    ("Matrix, The (1999)", "Action, Sci-Fi, Thriller"),
    ("Toy Story (1995)", "Adventure, Animation, Children"),
    ("Jurassic Park (1993)", "Action, Adventure, Sci-Fi"),
]

per_row = 3
for start in range(0, len(popular), per_row):
    cols = st.columns(per_row)

    for col, (title, genres) in zip(
        cols, popular[start:start + per_row]
    ):
        movie_id = title_to_id.get(title)
        if movie_id is None:
            continue
        with col:
            with st.container(border=True):
                #display movie poster at a consistent size
                display_poster(movie_id)
                st.markdown(f"**{title}**")
                st.caption(genres)
                mark_buttons(movie_id, "popular")

# ---------------------------------------------------------------------------
# Every marked movie, grouped by tier, where each mark can be changed or removed
# ---------------------------------------------------------------------------
marks = st.session_state.marks
n_marked = len(marks)

st.subheader("Your movies")
if n_marked < MIN_PICKS:
    progress_text = f"{n_marked} of {MIN_PICKS} marked"
else:
    progress_text = f"{n_marked} marked. Keep adding as many as you like."
st.progress(min(n_marked, MIN_PICKS) / MIN_PICKS, text=progress_text)

if not marks:
    st.caption("Movies you mark as love, like or seen show up here.")
else:
    counts = {t: sum(1 for v in marks.values() if v == t) for t in TIER_LABELS}
    tabs = st.tabs(
        [f"All ({n_marked})"]
        + [f"{TIER_LABELS[t]} ({counts[t]})" for t in TIER_LABELS]
    )
    for tab, tier_filter in zip(tabs, [None, *TIER_LABELS]):
        with tab:
            shown = [m for m, t in marks.items() if tier_filter in (None, t)]
            if not shown:
                st.caption("Nothing here yet.")
            for movie_id in shown:
                title_col, buttons_col = st.columns([3, 2], vertical_alignment="center")
                with title_col:
                    st.markdown(f"**{movie_title(movie_id)}**")
                    st.caption(movie_genres(movie_id))
                with buttons_col:
                    mark_buttons(movie_id, f"marks_{tier_filter or 'all'}")

st.markdown(
    """
    <style>
    .st-key-recs_btn button {
        height: 5em;
    }
    .st-key-recs_btn button p {
        font-size: 2em;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

ready_to_recommend = can_recommend(marks)


def show_recs():
    st.session_state.show_recs = True


#recs button
_, mid, _ = st.columns([1, 2, 1])
with mid:
    st.button(
        "Get your recommendations!",
        key="recs_btn",
        type="primary",
        on_click=show_recs,
        disabled=not ready_to_recommend or not model_ready,
        use_container_width=True,
    )
    if not model_ready:
        st.caption("The button unlocks once the recommender has loaded.")
    elif n_marked < MIN_PICKS:
        st.caption(f"Mark {MIN_PICKS - n_marked} more to unlock recommendations.")
    elif not ready_to_recommend:
        st.caption("Love or like at least one movie. Seen movies don't steer "
                   "the recommendations.")

# Recommendations, on the same page. They are recomputed from all current
# marks on every run (scoring is instant), so marking a recommendation, or
# changing a mark above, updates them straight away.
if st.session_state.show_recs and model_ready:
    st.divider()
    st.header("Recommended for you")

    if not ready_to_recommend:
        st.info(f"Mark at least {MIN_PICKS} movies, with at least one loved or "
                "liked, to see recommendations.")
    else:
        n_loved = sum(1 for t in marks.values() if t == "love")
        n_liked = sum(1 for t in marks.values() if t == "like")
        n_seen = sum(1 for t in marks.values() if t == "seen")
        st.caption(f"Based on {n_loved} loved and {n_liked} liked movies"
                   + (f", leaving out {n_seen} you've seen" if n_seen else "")
                   + ". Seen one of these? Mark it and you'll get a new pick in its place.")

        recs = model.recommend(dict(marks), k=N_RECS)

        cols = st.columns(N_RECS)
        for col, movie_id in zip(cols, recs):
            with col:
                with st.container(border=True):
                    display_poster(movie_id)
                    st.markdown(f"**{movie_title(movie_id)}**")
                    st.caption(movie_genres(movie_id))
                    for tier, label in TIER_LABELS.items():
                        st.button(
                            label,
                            key=f"rec_{tier}_{movie_id}",
                            on_click=set_mark,
                            args=(movie_id, tier, True),
                            use_container_width=True,
                        )
