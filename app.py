import streamlit as st

import bisect
import functools
import html
import re
import sys
import threading
import unicodedata
from pathlib import Path
sys.path.append(str(Path(__file__).parent / "src"))
from data import load_data, split_users, popular_enough, DATA_DIR, _read_dat
import knn
from knn import ItemKNNRecommender
import pandas as pd
import requests

st.set_page_config(
    page_title="Flick Finder",
    page_icon="🎬",
    layout="wide"
)

# Keep movie poster images consistent across cards, and small enough that a
# row of 5 cards fits on screen without scrolling.
POSTER_MAX_WIDTH = 150   # px
st.markdown(
    f"""
    <style>
    /* Movie posters inside Streamlit image elements */
    [data-testid="stImage"] img {{
        aspect-ratio: 2 / 3;
        object-fit: cover;
        width: 100%;
        max-width: {POSTER_MAX_WIDTH}px;
    }}
    /* Center the poster in its card */
    [data-testid="stImage"],
    [data-testid="stImageContainer"] {{
        margin-left: auto;
        margin-right: auto;
        align-items: center;
    }}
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
def build_model(loader=None):
    ratings, movies = load_data()
    train, _, _ = split_users(ratings)
    allowed = popular_enough(train)

    # Which movies the model will know, and how popular each one is, are ready
    # well before the model is. Search uses them as soon as they exist.
    if loader is not None:
        loader.popularity = ratings.movieId.value_counts().to_dict()
        loader.known = frozenset(int(m) for m in allowed)

    model = ItemKNNRecommender(
        n_neighbors=100,
        sim_power=2
    ).fit(train, allowed)

    catalog = movies[movies.movieId.isin(model.movie_ids)].set_index("movieId")
    title_to_id = {t: int(m) for m, t in catalog.title.items()}

    return model, catalog, title_to_id


class ModelLoader:
    """Builds the recommender in a background thread.
    Check .ready / .error; .result is (model, catalog, title_to_id) once ready.
    .known (movieIds the model can use) and .popularity ({movieId: number of
    ratings}) are set partway through, once the ratings have been read."""

    def __init__(self):
        self.result = None
        self.error = None
        self.known = None
        self.popularity = None
        self._done = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            self.result = build_model(self)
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
    movies = movies.set_index("movieId")
    movies["display"] = movies.title.map(display_title)
    return movies

# Title clean-up and search
# MovieLens stores titles as "Matrix, The (1999)" and keeps alternate titles
# in brackets, e.g. "Seven (a.k.a. Se7en) (1995)". Every title is shown in its
# natural form ("The Matrix (1999)"), and search ignores case, accents,
# punctuation and the words "the", "a" and "an". Results are ranked by how
# well they match, then by popularity (number of ratings), and small typos
# are forgiven ("godfahter" finds The Godfather).

# Articles MovieLens moves to the end of a title ("Postman, The", "Postino, Il")
_TRAILING_ARTICLE = re.compile(
    r"^(?P<rest>.+), (?P<art>The|A|An|La|Le|Les|L'|Il|Lo|El|Los|Las|Un|Une|Una|"
    r"Die|Der|Das|Ein|Eine|De|Het|Det|Den)$"
)
_YEAR = re.compile(r"\s*\((?P<year>\d{4})(?:[-–]\d{0,4})?\)\s*$")
_BRACKETS = re.compile(r"\s*\(([^()]*)\)\s*$")
_AKA = re.compile(r"^a\.?k\.?a\.?\s+", re.IGNORECASE)
_DANGLING_OR = re.compile(r"\s*(?::\s*or|:)\s*$", re.IGNORECASE)
# Words search ignores, in the title and in what the user types
SKIP_WORDS = {"the", "a", "an"}


def _front_article(title):
    """'Matrix, The' -> 'The Matrix'; "Homme, L'" -> "L'Homme"."""
    m = _TRAILING_ARTICLE.match(title.strip())
    if not m:
        return title.strip()
    art = m.group("art")
    return f"{art}{m.group('rest')}" if art.endswith("'") else f"{art} {m.group('rest')}"


def parse_title(raw):
    """Split a MovieLens title into (display title, year or None, alternate titles).
    'Seven (a.k.a. Se7en) (1995)' -> ('Seven', 1995, ['Se7en'])."""
    title = str(raw).strip()
    year = None
    m = _YEAR.search(title)
    if m:
        year = int(m.group("year"))
        title = title[:m.start()]
    alternates = []
    # Trailing bracketed groups are alternate titles: "(a.k.a. 12 Monkeys)", "(Léon)"
    while True:
        m = _BRACKETS.search(title)
        if not m or m.start() == 0:
            break
        alternates.insert(0, _front_article(_AKA.sub("", m.group(1))))
        title = title[:m.start()]
    # A bracketed subtitle joined with ": Or" or ":", as in "Birdman: Or (The
    # Unexpected Virtue of Ignorance)", leaves the connector dangling: drop it
    # so the title reads "Birdman". The subtitle stays searchable.
    if alternates:
        title = _DANGLING_OR.sub("", title)
    return _front_article(title), year, alternates


def display_title(raw):
    """The title as people write it, with the year: 'The Matrix (1999)'."""
    title, year, _ = parse_title(raw)
    return f"{title} ({year})" if year else title


def search_words(text):
    """Lower-case words without accents or punctuation, skipping 'the', 'a', 'an'.
    "Schindler's List" -> ['schindlers', 'list']; 'Spider-Man' -> ['spider', 'man']."""
    text = unicodedata.normalize("NFKD", str(text))
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = text.replace("&", " and ")
    text = re.sub(r"['’.]", "", text)          # "don't" -> "dont", "A.I." -> "ai"
    words = re.findall(r"[a-z0-9]+", text)
    kept = [w for w in words if w not in SKIP_WORDS]
    return kept or words                        # a title that is only "The" still matches


def typo_distance(a, b, limit):
    """Edits (insert, delete, change, swap two neighbors) to turn a into b,
    or limit + 1 as soon as it is clear the answer is over limit."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev2 = None
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cost = a[i - 1] != b[j - 1]
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if (i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]):
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        if min(cur) > limit:
            return limit + 1
        prev2, prev = prev, cur
    return prev[-1]


def _word_starts(words):
    """Positions where each word starts once the words are squashed together."""
    starts, pos = set(), 0
    for w in words:
        starts.add(pos)
        pos += len(w)
    return starts


def _found_at_word_start(part, squashed, starts):
    """Whether `part` covers whole words of `squashed`: it starts where a word
    starts and, if it runs into a second word, ends where a word ends. So
    "spiderman" matches "spiderman2" (Spider-Man 2), but "toy" does not match
    "310toyuma" (3:10 to Yuma)."""
    ends = {s for s in starts if s} | {len(squashed)}
    i = squashed.find(part)
    while i != -1:
        end = i + len(part)
        crosses = any(i < s < end for s in starts)
        if i in starts and (not crosses or end in ends):
            return True
        i = squashed.find(part, i + 1)
    return False


def allowed_typos(word):
    """Short words must be exact; longer words may have one or two typos."""
    if word.isdigit() or len(word) < 4:
        return 0
    return 1 if len(word) < 8 else 2


class TitleIndex:
    """Search index over every movie title. Built once per dataset."""

    def __init__(self, movies):
        self.ids = []
        self.display = []
        self.compact = []     # every searchable name squashed together: 'spiderman2'
        self.word_starts = [] # where each word starts in those squashed names
        self.year = []
        self.word_rows = {}   # word -> set of rows whose title has it
        for row, (movie_id, raw) in enumerate(movies.title.items()):
            title, year, alternates = parse_title(raw)
            self.ids.append(int(movie_id))
            self.display.append(f"{title} ({year})" if year else title)
            self.year.append(year)
            names = [title, *alternates]
            self.compact.append(["".join(search_words(n)) for n in names])
            self.word_starts.append([_word_starts(search_words(n)) for n in names])
            for word in {w for n in names for w in search_words(n)} | ({str(year)} if year else set()):
                self.word_rows.setdefault(word, set()).add(row)
        self.vocab = sorted(self.word_rows)
        self.vocab_by_length = {}
        for w in self.vocab:
            self.vocab_by_length.setdefault(len(w), []).append(w)

    def _prefix_words(self, word):
        start = bisect.bisect_left(self.vocab, word)
        end = bisect.bisect_left(self.vocab, word + "￿")
        return self.vocab[start:end]

    @functools.lru_cache(maxsize=2048)
    def _typo_words(self, word, as_prefix):
        """Words within a couple of typos of `word` (or, if as_prefix, words that
        start with something within a couple of typos of it)."""
        limit = allowed_typos(word)
        if limit == 0:
            return ()
        found = []
        lengths = range(len(word) - limit, len(word) + limit + 1)
        if as_prefix:   # longer words may start with a near-miss of `word`
            lengths = range(len(word) - limit, max(self.vocab_by_length) + 1)
        for w in (w for n in lengths for w in self.vocab_by_length.get(n, ())):
            if typo_distance(word, w, limit) <= limit:
                found.append(w)
            elif as_prefix and len(w) > len(word) and min(
                typo_distance(word, w[:len(word) + d], limit) for d in (-1, 0, 1)
            ) <= limit:
                found.append(w)
        return tuple(found)

    def _match(self, words, typos):
        """{row: number of query words matched only with a typo}."""
        result = None
        for i, word in enumerate(words):
            rows = {}
            # Any word may be typed partly ("lor of the rin"); the last one usually is.
            for w in self._prefix_words(word):
                for r in self.word_rows[w]:
                    rows[r] = 0
            if typos:
                for w in self._typo_words(word, i == len(words) - 1):
                    for r in self.word_rows[w]:
                        rows.setdefault(r, 1)
            if result is None:
                result = rows
            else:
                result = {r: result[r] + t for r, t in rows.items() if r in result}
            if not result:
                return {}
        return result or {}

    def search(self, query, known=None, popularity=None, limit=8):
        """Best matches for `query` as (movieId, display title, close_match) tuples.
        known: if given, only these movieIds are returned (movies the model knows).
        popularity: {movieId: number of ratings}, used to rank equally good matches.
        close_match is True when a result only matched with a typo."""
        words = search_words(query)
        if not words:
            return []
        squashed = "".join(words)
        popularity = popularity or {}

        def usable(row):
            return known is None or self.ids[row] in known

        hits = {r: t for r, t in self._match(words, typos=False).items() if usable(r)}
        # Words typed together or apart: "spiderman" finds "Spider-Man"
        for row, names in enumerate(self.compact):
            if row not in hits and any(squashed in n for n in names) and usable(row):
                if any(_found_at_word_start(squashed, n, starts)
                       for n, starts in zip(names, self.word_starts[row])):
                    hits[row] = 0
        # Only look for typos when the exact search comes up short
        if len(hits) < limit:
            for r, t in self._match(words, typos=True).items():
                if r not in hits and usable(r):
                    hits[r] = t

        def rank(row):
            names = self.compact[row]
            if squashed in names:
                closeness = 0        # the whole title: "heat" -> Heat
            elif any(n.startswith(squashed) for n in names):
                closeness = 1        # start of the title: "godfather" -> The Godfather Part II
            else:
                closeness = 2
            # then more popular, then shorter (nearer the query), then newer
            return (hits[row], closeness, -popularity.get(self.ids[row], 0),
                    len(self.display[row]), -(self.year[row] or 0))

        best = sorted(hits, key=rank)[:limit]
        return [(self.ids[r], self.display[r], hits[r] > 0) for r in best]


@st.cache_resource(show_spinner=False)
def get_title_index(dataset_dir):
    return TitleIndex(load_movies())


loader = get_model_loader()
model_ready = loader.ready

# Every movie title, so marks made before the model loads always have a name.
all_movies = load_movies()
title_index = get_title_index(str(DATA_DIR))
title_to_id = {t: int(m) for m, t in all_movies.title.items()}
model = loader.result[0] if model_ready else None

# Movies the model knows, once the ratings have been read (None until then;
# search shows every movie in the meantime).
known_movies = loader.known
movie_popularity = loader.popularity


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
    elif loader.known is not None and known_movies is None:
        st.rerun(scope="app")   # search can now hide movies the model won't know
    else:
        st.info("Loading the recommender...")


# Love / like / seen marks
# Each marked movie has a tier, as in the progress report: "love" counts
# double (weight 2), "like" counts once (weight 1), and "seen" (weight 0) only
# keeps the movie out of the results. The weights live in knn.TIER_WEIGHTS;
# the app passes {movieId: tier} straight to model.recommend().
MIN_PICKS = 5   # movies needed before recommendations unlock
N_RECS = 5      # recommendations shown at a time
PER_ROW = 5     # cards per row, for popular movies and recommendations

TIER_LABELS = {"love": "Love", "like": "Like", "seen": "Seen"}
TIER_NAMES = {"love": "Loved", "like": "Liked", "seen": "Seen"}

if "marks" not in st.session_state:
    st.session_state.marks = {}       # {movieId: "love" | "like" | "seen"}, in the order added
if "show_recs" not in st.session_state:
    st.session_state.show_recs = False
if "recs_shown" not in st.session_state:
    st.session_state.recs_shown = N_RECS   # grows by N_RECS with each "Show more"


def movie_title(movie_id):
    return all_movies.display.get(movie_id, f"Movie {movie_id}")


def movie_genres(movie_id):
    genres = all_movies.genres.get(movie_id, "")
    return genres.replace("|", ", ") if isinstance(genres, str) else ""


def movie_genre_set(movie_id):
    genres = all_movies.genres.get(movie_id, "")
    return set(genres.split("|")) if isinstance(genres, str) else set()


# Release year of every movie, from its title ("Heat (1995)" -> 1995)
movie_years = dict(zip(title_index.ids, title_index.year))


def set_mark(movie_id, tier, from_recs=False):
    st.session_state.marks[movie_id] = tier
    st.session_state.marks_changed = True
    if from_recs:
        # Recommendations are recomputed from all marks on every run, so the
        # marked movie drops out and new ones take its place.
        st.toast(f"Marked {movie_title(movie_id)} as {TIER_NAMES[tier].lower()}. "
                 "Your recommendations have been updated.")


def remove_mark(movie_id):
    st.session_state.marks.pop(movie_id, None)
    st.session_state.marks_changed = True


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


# A recommendation's score is the sum of what each loved/liked movie gave it:
# similarity ** sim_power * tier weight, for every pick that has it among its
# nearest neighbors (see knn.py). The ⓘ next to the badge names every pick that
# gave it points, biggest contribution first. The badge compares each score
# with the best one, because raw scores can't be compared between users (more
# picks means bigger sums), so no numbers are shown.
REASON_MAX_PICKS = 8       # picks named in a reason; any beyond that are counted
REASON_MAIN_SHARE = 0.3    # picks giving >= 30% of the top pick's points are the main reason

# (lowest score relative to the best, badge, color); checked top to bottom
SCORE_BADGES = [
    (0.9, "Top pick", "#1b7f3b"),
    (0.7, "Strong match", "#2a62c9"),
    (0.0, "Worth a try", "#7a5af8"),
]
POPULAR_BADGE = ("Popular pick", "#8a6100")
TIER_VERBS = {"love": "loved", "like": "liked"}

st.markdown(
    """
    <style>
    .rec-badge-row {
        display: flex;
        align-items: center;
        gap: 0.4em;
        margin-bottom: 0.3em;
    }
    .rec-badge {
        display: inline-block;
        padding: 0.1em 0.6em;
        border-radius: 999px;
        color: white;
        font-size: 0.8em;
        font-weight: 600;
    }
    /* The little "i" next to the badge; hover (or tap) to see why it was picked */
    .rec-info {
        position: relative;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 1.25em;
        height: 1.25em;
        border-radius: 50%;
        border: 1px solid currentColor;
        font-size: 0.8em;
        font-weight: 700;
        font-style: italic;
        font-family: Georgia, serif;
        opacity: 0.6;
        cursor: help;
        outline: none;
    }
    .rec-info:hover, .rec-info:focus { opacity: 1; }
    .rec-info .rec-tip {
        visibility: hidden;
        opacity: 0;
        transition: opacity 0.15s;
        position: absolute;
        bottom: 1.7em;
        left: 50%;
        transform: translateX(-50%);
        z-index: 1000;
        width: max-content;
        max-width: 240px;
        padding: 0.5em 0.7em;
        border-radius: 6px;
        background: #262730;
        color: #fafafa;
        font-family: "Source Sans", "Source Sans Pro", sans-serif;
        font-style: normal;
        font-weight: 400;
        font-size: 1.05em;
        line-height: 1.35;
        text-align: left;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.25);
        pointer-events: none;
    }
    .rec-info:hover .rec-tip, .rec-info:focus .rec-tip {
        visibility: visible;
        opacity: 1;
    }
    /* Let the tooltip spill outside its card instead of being cut off */
    [data-testid="stVerticalBlockBorderWrapper"],
    [data-testid="stColumn"],
    [data-testid="stMarkdownContainer"] {
        overflow: visible !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def pick_contributions(model, marks, movie_id):
    """[(pick movieId, tier, points), ...] for the loved/liked picks that gave
    `movie_id` points, most points first. Mirrors ItemKNNRecommender._knn_scores."""
    row = model.movie_index.get(movie_id)
    if row is None:
        return []
    k_nb = min(model.n_neighbors, model.nbr_idx.shape[1])
    found = []
    for pick, tier in marks.items():
        weight = knn.TIER_WEIGHTS.get(tier)
        pick_row = model.movie_index.get(pick)
        if weight is None or pick_row is None:
            continue
        hits = (model.nbr_idx[pick_row, :k_nb] == row).nonzero()[0]
        if hits.size:
            sim = float(model.nbr_sim[pick_row, hits[0]])
            if sim > 0:
                found.append((pick, tier, sim ** model.sim_power * weight))
    return sorted(found, key=lambda x: -x[2])


def short_title(movie_id):
    """'The Matrix' for 'Matrix, The (1999)'."""
    raw = all_movies.title.get(movie_id)
    return parse_title(raw)[0] if raw is not None else movie_title(movie_id)


def _join(items):
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _tier_phrase(picks):
    """'loved A and B and liked C' for [(movieId, tier, points), ...], loved first."""
    parts = []
    for tier in ("love", "like"):
        # titles without the year read better in a sentence: "loved Coraline"
        titles = [short_title(m) for m, t, _ in picks if t == tier]
        if titles:
            parts.append(f"{TIER_VERBS[tier]} {_join(titles)}")
    return " and ".join(parts)


def reason_line(contributions):
    """Names every pick that gave this movie points (up to REASON_MAX_PICKS),
    split into the ones that mattered most and the smaller nudges, e.g.
    'Mostly because you loved Gone Girl and Black Swan. Also a smaller nudge
    from: you loved Get Out.'
    The order the user marked movies in plays no part: points come only from
    how similar each pick is to this movie (see pick_contributions)."""
    if not contributions:
        return "Similar to movies you loved and liked."
    named = contributions[:REASON_MAX_PICKS]
    best = named[0][2]
    main = [c for c in named if c[2] >= REASON_MAIN_SHARE * best]
    minor = [c for c in named if c[2] < REASON_MAIN_SHARE * best]
    line = ("Because you " if not minor else "Mostly because you ") + _tier_phrase(main) + "."
    if minor:
        line += " Also a smaller nudge from: you " + _tier_phrase(minor) + "."
    extra = len(contributions) - len(named)
    if extra:
        line += f" Plus {extra} more of your picks."
    return line


def score_badge(score, best):
    """Badge for a score relative to the best recommendation's score."""
    if score <= 0 or best <= 0:
        return POPULAR_BADGE
    ratio = score / best
    for lowest, label, color in SCORE_BADGES:
        if ratio >= lowest:
            return label, color
    return SCORE_BADGES[-1][1:]


# Result filters and "Show more"
@st.cache_data(show_spinner=False)
def model_filter_options(movie_ids):
    """(sorted genres, (first year, last year)) over the movies the model knows."""
    genres = set()
    years = []
    for m in movie_ids:
        genres |= movie_genre_set(int(m))
        year = movie_years.get(int(m))
        if year:
            years.append(year)
    genres.discard("(no genres listed)")
    genres.discard("")
    return sorted(genres), ((min(years), max(years)) if years else (1900, 2030))


def reset_shown():
    st.session_state.recs_shown = N_RECS


def show_more():
    st.session_state.recs_shown += N_RECS


def reset_filters(full_years):
    st.session_state.filter_genres = []
    st.session_state.filter_years = full_years
    reset_shown()


def balance_across_picks(ranked, model, marks):
    """Reorder [(movieId, score), ...] so each loved/liked pick gets its share.

    Some picks have many close neighbors (popular, well-rated movies) and give
    out far more points than niche ones, so they can take every top slot. Here
    each recommendation is filed under the pick that gave it the most points,
    then the list is dealt out round-robin: each round takes the best remaining
    movie from every pick's group, strongest group first. Scores are unchanged
    (badges still compare with the best score); only the order moves. Movies
    no pick gave points to (popular fill-ins) keep their place at the end.
    Mirrors the neighbor lookup in pick_contributions()."""
    k_nb = min(model.n_neighbors, model.nbr_idx.shape[1])
    # points each loved/liked pick gives each of its neighbors: {pick: {row: points}}
    gives = {}
    for pick, tier in marks.items():
        weight = knn.TIER_WEIGHTS.get(tier)
        pick_row = model.movie_index.get(pick)
        if weight is None or pick_row is None:
            continue
        sims = model.nbr_sim[pick_row, :k_nb]
        gives[pick] = {int(r): float(s) ** model.sim_power * weight
                       for r, s in zip(model.nbr_idx[pick_row, :k_nb], sims) if s > 0}
    if len(gives) < 2:
        return ranked

    groups = {pick: [] for pick in gives}   # already in ranked order
    rest = []
    for movie_id, score in ranked:
        row = model.movie_index.get(movie_id)
        top = max(gives, key=lambda p: gives[p].get(row, 0.0))
        if score > 0 and gives[top].get(row, 0.0) > 0:
            groups[top].append((movie_id, score))
        else:
            rest.append((movie_id, score))

    balanced = []
    queues = [g for g in groups.values() if g]
    while queues:
        queues.sort(key=lambda g: -g[0][1])   # strongest remaining group first
        for g in queues:
            balanced.append(g.pop(0))
        queues = [g for g in queues if g]
    return balanced + rest


def badge_html(label, color, reason):
    """The badge, with an ⓘ that shows `reason` on hover (or tap)."""
    return (
        '<div class="rec-badge-row">'
        f'<span class="rec-badge" style="background:{color}">{html.escape(label)}</span>'
        f'<span class="rec-info" tabindex="0" aria-label="{html.escape(reason)}">i'
        f'<span class="rec-tip">{html.escape(reason)}</span></span>'
        '</div>'
    )


def show_recs():
    st.session_state.show_recs = True


# Page
# A mark changed and this is a full-page run, so the search fragment doesn't
# need to ask for one (see search_section).
st.session_state.marks_changed = False

# Every marked movie
all_marks = st.session_state.marks

# Search hides movies the recommender doesn't know, but until the ratings have
# loaded it can't tell which those are. A movie marked in that window may turn
# out to be one the model can't use. It stays on the list, flagged, but doesn't
# count toward the minimum or go into the recommender.
unknown_marks = set() if known_movies is None else {
    m for m in all_marks if m not in known_movies
}
marks = {m: t for m, t in all_marks.items() if m not in unknown_marks}
n_marked = len(marks)
ready_to_recommend = can_recommend(marks)

st.title("🎬 FLICK FINDER")
model_status()

st.header("Find your next favorite movie!")
st.write(f"Mark at least {MIN_PICKS} movies to discover what to watch next. "
         "There's no upper limit, and the more you mark, the better the picks.")

# Progress and the recommendations button sit at the top of the page, so they
# never scroll out of reach as the lists below grow. Recommendations appear
# right underneath.
st.markdown(
    """
    <style>
    .st-key-recs_btn button {
        min-height: 3.2em;
    }
    .st-key-recs_btn button p {
        font-size: 1.3em;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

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
        st.caption("Love or like at least one movie.")
    # completion bar under the button
    if n_marked < MIN_PICKS:
        progress_text = f"{n_marked} of {MIN_PICKS} marked"
    else:
        progress_text = f"{n_marked} marked. Keep adding as many as you like."
    st.progress(min(n_marked, MIN_PICKS) / MIN_PICKS, text=progress_text)

# Sidebar: your picks at a glance, grouped by tier, always in view while you
# search or browse recommendations. Each one can be removed with ✕; changing a
# tier is done with the full buttons under "Your movies".
st.markdown(
    """
    <style>
    [data-testid="stSidebar"] .side-pick {
        font-size: 0.9em;
        line-height: 1.25;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Your picks")
    st.progress(
        min(n_marked, MIN_PICKS) / MIN_PICKS,
        text=(f"{n_marked} of {MIN_PICKS} marked" if n_marked < MIN_PICKS
              else f"{n_marked} marked"),
    )
    if not all_marks:
        st.caption("Movies you mark as love, like or seen show up here.")
    for tier, label in TIER_LABELS.items():
        in_tier = [m for m, t in all_marks.items() if t == tier]
        if not in_tier:
            continue
        st.markdown(f"**{label}** ({len(in_tier)})")
        for movie_id in in_tier:
            title_col, remove_col = st.columns([5, 1], vertical_alignment="center")
            with title_col:
                flag = "⚠️ " if movie_id in unknown_marks else ""
                st.markdown(
                    f'<div class="side-pick">{flag}{html.escape(movie_title(movie_id))}</div>',
                    unsafe_allow_html=True,
                )
            with remove_col:
                st.button(
                    "✕",
                    key=f"side_remove_{movie_id}",
                    help="Remove this mark",
                    on_click=remove_mark,
                    args=(movie_id,),
                )

# Recommendations, right under the button. They are recomputed from all current
# marks on every run (scoring is instant), so marking a recommendation, or
# changing a mark below, updates them straight away.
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
                   + ". Hover over ⓘ to see why a movie was picked. Seen one of "
                     "these? Mark it and you'll get a new pick in its place.")

        # Rank every movie the model knows, so the filters below can dig past
        # the top few (movies with no KNN score come last as popular fill-ins).
        ranked = model.recommend_with_scores(dict(marks), k=len(model.movie_ids))
        # Badges compare with the best recommendation overall, not the best one
        # left after filtering, so a weak match in a narrow genre isn't sold
        # as a "Top pick".
        best_score = max((s for _, s in ranked), default=0.0)

        genre_options, model_years = model_filter_options(tuple(model.movie_ids))
        st.toggle(
            "Balance across my picks",
            value=True,
            key="balance_recs",
            on_change=reset_shown,
            help="On: every movie you loved or liked gets its own recommendations "
                 "near the top, instead of a few strongly connected picks taking "
                 "every slot. Off: the model's raw ranking.",
        )
        filter_cols = st.columns([3, 2, 1], vertical_alignment="bottom")
        with filter_cols[0]:
            chosen_genres = st.multiselect(
                "Genres",
                genre_options,
                key="filter_genres",
                placeholder="Any genre",
                on_change=reset_shown,
                help="Show movies in any of the chosen genres.",
            )
        with filter_cols[1]:
            if model_years[0] < model_years[1]:
                if "filter_years" not in st.session_state:
                    st.session_state.filter_years = model_years
                year_range = st.slider(
                    "Release year",
                    min_value=model_years[0],
                    max_value=model_years[1],
                    key="filter_years",
                    on_change=reset_shown,
                )
            else:
                year_range = model_years
        with filter_cols[2]:
            filters_on = bool(chosen_genres) or tuple(year_range) != tuple(model_years)
            st.button("Reset filters", key="reset_filters", on_click=reset_filters,
                      args=(model_years,), disabled=not filters_on,
                      use_container_width=True)

        def passes(movie_id):
            if chosen_genres and not (movie_genre_set(movie_id) & set(chosen_genres)):
                return False
            if tuple(year_range) != tuple(model_years):
                year = movie_years.get(movie_id)
                if year is None or not (year_range[0] <= year <= year_range[1]):
                    return False
            return True

        matching = [(m, s) for m, s in ranked if passes(m)]
        if st.session_state.get("balance_recs", True):
            matching = balance_across_picks(matching, model, marks)
        recs = matching[:st.session_state.recs_shown]

        if not recs:
            st.info("No recommendations match these filters. Try widening them.")

        for start in range(0, len(recs), PER_ROW):
            cols = st.columns(PER_ROW)
            for col, (movie_id, score) in zip(cols, recs[start:start + PER_ROW]):
                badge = score_badge(score, best_score)
                if badge == POPULAR_BADGE:
                    reason = "Popular with lots of viewers. Mark more movies for more personal picks."
                else:
                    reason = reason_line(pick_contributions(model, marks, movie_id))
                with col:
                    with st.container(border=True):
                        display_poster(movie_id)
                        st.markdown(badge_html(*badge, reason), unsafe_allow_html=True)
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

        if len(matching) > len(recs):
            _, more_col, _ = st.columns([2, 1, 2])
            with more_col:
                st.button("Show more", key="show_more", on_click=show_more,
                          use_container_width=True)
        elif recs and filters_on:
            st.caption("That's every recommendation that matches these filters.")

    st.divider()

st.subheader("Search for a movie")

SEARCH_RESULTS = 8


def search_box():
    """The search field. It updates as you type (after a short pause) where the
    installed Streamlit supports it, and on Enter otherwise."""
    kwargs = dict(
        placeholder="Start typing a title, e.g. matrix, godfather, toy story...",
        label_visibility="collapsed",
        key="search",
    )
    try:
        return st.text_input("Movie title", live="300ms", **kwargs)
    except TypeError:  # Streamlit without live text input
        return st.text_input("Movie title", **kwargs)


# The search lives in a fragment so typing reruns only the search results, not
# the whole page. Marking a movie here still has to refresh the progress,
# "Your movies" and the recommendations, so a mark made in the search reruns
# the full page.
@st.fragment
def search_section():
    if st.session_state.get("marks_changed"):
        st.rerun(scope="app")

    search_col, _ = st.columns([2, 1])
    with search_col:
        search = search_box()

    if not search.strip():
        return

    results = title_index.search(
        search,
        known=known_movies,
        popularity=movie_popularity,
        limit=SEARCH_RESULTS,
    )

    if not results:
        st.caption("No matches. Try a different title.")
        return
    if all(close for _, _, close in results):
        st.caption(f"No exact matches for “{search.strip()}”. Showing the closest titles.")
    if known_movies is None:
        st.caption("Still loading ratings, so results aren't sorted by popularity yet "
                   "and may include movies the recommender can't use.")

    # Each matching movie with its poster, title and love/like/seen buttons
    for movie_id, title, _ in results:
        with st.container(border=True):
            image_col, info_col = st.columns([1, 4])
            with image_col:
                poster = get_poster(movie_id)
                if poster:
                    st.image(poster, width=100)
                else:
                    st.caption("Poster unavailable")
            with info_col:
                st.markdown(f"**{title}**")
                st.caption(movie_genres(movie_id))
                mark_buttons(movie_id, "search")


search_section()

st.subheader("Popular movies others like")
st.caption("Suggested starting points")

# The 10 most-rated movies in MovieLens, most-rated first (movieIds are the same
# across the MovieLens datasets). A couple of spares fill in if the model can't
# use one of them on the current dataset.
POPULAR_IDS = [
    356,   # Forrest Gump
    318,   # The Shawshank Redemption
    296,   # Pulp Fiction
    593,   # The Silence of the Lambs
    2571,  # The Matrix
    260,   # Star Wars: Episode IV - A New Hope
    480,   # Jurassic Park
    527,   # Schindler's List
    110,   # Braveheart
    589,   # Terminator 2: Judgment Day
    2959,  # Fight Club (spare)
    1,     # Toy Story (spare)
]
N_POPULAR = 10

popular = [
    m for m in POPULAR_IDS
    if m in all_movies.index and (known_movies is None or m in known_movies)
][:N_POPULAR]

# Narrow cards: tighten the Love / Like / Seen buttons so they fit on one line
st.markdown(
    """
    <style>
    .st-key-popular_grid button {
        padding: 0.2rem 0.25rem;
        min-height: 2rem;
    }
    .st-key-popular_grid button p {
        font-size: 0.85rem;
        white-space: nowrap;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.container(key="popular_grid"):
    for start in range(0, len(popular), PER_ROW):
        cols = st.columns(PER_ROW)
        for col, movie_id in zip(cols, popular[start:start + PER_ROW]):
            with col:
                with st.container(border=True):
                    # display movie poster at a consistent size
                    display_poster(movie_id)
                    st.markdown(f"**{movie_title(movie_id)}**")
                    st.caption(movie_genres(movie_id))
                    mark_buttons(movie_id, "popular")

# Every marked movie, grouped by tier, where each mark can be changed or removed
st.subheader("Your movies")

if unknown_marks:
    n = len(unknown_marks)
    st.warning(
        f"{n} of your movies {'has' if n == 1 else 'have'} too few ratings for the "
        "recommender to use, so " + ("it doesn't" if n == 1 else "they don't")
        + f" count toward the {MIN_PICKS} or shape your picks. "
        + ("It's marked ⚠️ below. You can keep it or remove it." if n == 1 else
           "They're marked ⚠️ below. You can keep them or remove them.")
    )

if not all_marks:
    st.caption("Movies you mark as love, like or seen show up here.")
else:
    counts = {t: sum(1 for v in all_marks.values() if v == t) for t in TIER_LABELS}
    tabs = st.tabs(
        [f"All ({len(all_marks)})"]
        + [f"{TIER_LABELS[t]} ({counts[t]})" for t in TIER_LABELS]
    )
    for tab, tier_filter in zip(tabs, [None, *TIER_LABELS]):
        with tab:
            shown = [m for m, t in all_marks.items() if tier_filter in (None, t)]
            if not shown:
                st.caption("Nothing here yet.")
            for movie_id in shown:
                title_col, buttons_col = st.columns([3, 2], vertical_alignment="center")
                with title_col:
                    flag = "⚠️ " if movie_id in unknown_marks else ""
                    st.markdown(f"{flag}**{movie_title(movie_id)}**")
                    if flag:
                        st.caption("Too few ratings for the recommender to use.")
                    st.caption(movie_genres(movie_id))
                with buttons_col:
                    mark_buttons(movie_id, f"marks_{tier_filter or 'all'}")
