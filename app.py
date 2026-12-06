import streamlit as st

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent / "src"))
from data import load_data, split_users, popular_enough, DATA_DIR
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

# Connect backend recommendation model
@st.cache_resource(show_spinner="Loading the recommender...")
def load_model():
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


model, catalog, title_to_id = load_model()

def add_movie(title):
    if "picks" not in st.session_state:
        st.session_state.picks = []
    if title not in st.session_state.picks and len(st.session_state.picks) < 5:
        st.session_state.picks.append(title)

if "page" not in st.session_state:
    st.session_state.page = "home"
if "recs" not in st.session_state:
    st.session_state.recs = []

def go_home():
    st.session_state.page = "home"

#new results page 
if st.session_state.page == "results":
    st.title("🎬 Flick Finder")
    st.header("Recommended for you")
    st.caption("Based on your 5 favorite movies")

    recs = st.session_state.recs
    per_row = 3

    for start in range(0, len(recs), per_row):
        cols = st.columns(per_row)

        for col, (title, genres) in zip(
            cols, recs[start:start + per_row]
        ):
            with col:
                with st.container(border=True):
                    #display movie poster
                    movie_id = title_to_id.get(title)

                    if movie_id is not None:
                        display_poster(movie_id)

                    st.markdown(f"**{title}**")
                    st.caption(genres)

    st.button("← Back", on_click=go_home)
    st.stop()

st.title("🎬 FLICK FINDER")

st.header("Find your next favorite movie!")
st.write("Choose five movies you love to discover what to watch next.")

st.subheader("Search for your favorite movie")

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
        title = movie["title"]

        # Get the poster using the MovieLens movie ID
        poster = get_poster(int(movie_id))

        # Keep the poster, title, and Add button together
        with st.container(border=True):
            image_col, info_col = st.columns([1, 4])

            # Display the movie poster
            with image_col:
                if poster:
                    st.image(poster, width=100)
                else:
                    st.caption("Poster unavailable")

            # Display the movie details and selection button
            with info_col:
                st.markdown(f"**{title}**")
                st.caption(movie["genres"].replace("|", ", "))

                # Add the movie to the user's five favorites
                st.button(
                    "➕ Add",
                    key=f"search_{movie_id}",
                    on_click=add_movie,
                    args=(title,),
                    disabled=(
                        title in st.session_state.get("picks", [])
                        or len(st.session_state.get("picks", [])) >= 5
                    ),
                )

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
        with col:
            with st.container(border=True):

                #display movie poster at a consistent size
                movie_id = title_to_id.get(title)

                if movie_id is not None:
                    display_poster(movie_id)

                # movie_id = title_to_id.get(title)

                # if movie_id is not None:
                #     poster = get_poster(movie_id)

                #     if poster:
                #         st.image(poster, width=180)
                #     else:
                #         st.caption("Poster unavailable")

                st.markdown(f"**{title}**")
                st.caption(genres)

                st.button(
                    "➕ Add",
                    key=f"add_{title}",
                    on_click=add_movie,
                    args=(title,),
                    disabled=(
                        title in st.session_state.get("picks", [])
                        or len(st.session_state.get("picks", [])) >= 5
                    ),
                )

if "picks" not in st.session_state:
    st.session_state.picks = []

picks = st.session_state.picks
st.subheader("Your selected favorite movies")
st.progress(len(picks) / 5, text=f"{len(picks)} of 5 selected")
for title in picks:
    st.write(f"• {title}")

if "recs" not in st.session_state:
    st.session_state.recs = []

def generate_recs():
    ids = [title_to_id[t] for t in st.session_state.picks if t in title_to_id]
    recs = model.recommend(ids, k=5)
    st.session_state.recs = [
        (catalog.title[m], catalog.genres[m].replace("|", ", ")) for m in recs
    ]
    st.session_state.page = "results"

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

#recs button
_, mid, _ = st.columns([1, 2, 1])
with mid:
    st.button(
        "Get your recommendations!",
        key="recs_btn",
        type="primary",
        on_click=generate_recs,
        disabled=len(st.session_state.picks) != 5,
        use_container_width=True,
    )
