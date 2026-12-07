import html
import os
import sys
import pickle
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import streamlit as st

# Ensure recommender_app directory is on sys.path for local module import
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from functions import (
    fetch_posters_batch,
    get_local_poster_path,
    hybrid_recommender,
    local_image_to_data_uri,
)

st.set_page_config(
    page_title="Personalized Movie Recommender",
    page_icon="🎬",
    layout="wide"
)

# Data file paths
CONTENT_PATH = os.path.join(BASE_DIR, 'clean_content.csv')
RATINGS_PATH = os.path.join(BASE_DIR, 'ratings_title.csv')
SIM_MATRIX_PATH = os.path.join(BASE_DIR, 'movie_similarity_matrix.pkl')
POSTERS_DIR = os.path.join(BASE_DIR, 'posters')


@st.cache_data
def load_data():
    df_content = pd.read_csv(CONTENT_PATH)
    df_user = pd.read_csv(RATINGS_PATH)
    df_user.rename(columns={'userId': 'user_id', 'movieId': 'movie_id'}, inplace=True)
    return df_content, df_user


@st.cache_resource
def load_similarity_matrix(df_content):
    if os.path.exists(SIM_MATRIX_PATH):
        with open(SIM_MATRIX_PATH, 'rb') as f:
            content_similarity = pickle.load(f)
    else:
        # Fallback calculation if similarity matrix pkl is missing
        tfidf = TfidfVectorizer(min_df=1, max_df=0.85)
        tfidf_mat = tfidf.fit_transform(df_content['body'].fillna(''))
        sent = sparse.csr_matrix((0.2 * df_content['sentiment_score'].fillna(0)).values[:, None])
        combined = sparse.hstack([tfidf_mat, sent], format='csr')
        content_similarity = cosine_similarity(combined).astype(np.float32)
        try:
            with open(SIM_MATRIX_PATH, 'wb') as f:
                pickle.dump(content_similarity, f, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception:
            pass

    return pd.DataFrame(
        content_similarity,
        index=df_content['title'].values,
        columns=df_content['title'].values
    )


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_online_posters_cached(pairs_tuple):
    """Fetch and locally save missing movie posters online."""
    return fetch_posters_batch(pairs_tuple, posters_dir=POSTERS_DIR, save_local=True)


def get_posters_map(pairs_tuple):
    """Resolve posters from local offline storage first, falling back to cached online fetch."""
    resolved = {}
    missing = []
    for imdb_id, tmdb_id in pairs_tuple:
        key = str(imdb_id).strip()
        if not key:
            continue
        local_path = get_local_poster_path(key, posters_dir=POSTERS_DIR)
        if local_path:
            resolved[key] = local_path
        else:
            missing.append((key, tmdb_id))

    if missing:
        fetched = fetch_online_posters_cached(tuple(missing))
        resolved.update(fetched)
    return resolved


def to_table_image_src(poster_src):
    """Convert local image path to base64 data URI for ImageColumn, or pass URL through."""
    if not poster_src or pd.isna(poster_src):
        return None
    src_str = str(poster_src)
    if src_str.startswith(('http://', 'https://', 'data:')):
        return src_str
    return local_image_to_data_uri(src_str)


def render_poster_placeholder(title):
    """Render a clean styled placeholder when a poster image is unavailable."""
    safe_title = html.escape(str(title))
    st.markdown(
        f"""
        <div style="
            aspect-ratio: 2 / 3;
            width: 100%;
            background: linear-gradient(135deg, #1e293b, #334155);
            color: #e2e8f0;
            border-radius: 8px;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            text-align: center;
            padding: 12px;
            font-size: 0.9rem;
        ">
            <div style="font-size: 2rem; margin-bottom: 8px;">🎬</div>
            <div>{safe_title}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# Load cached resources
df_content, df_user = load_data()
df_content_sim = load_similarity_matrix(df_content)

# Lookup map for fast metadata access by title
movie_meta_map = (
    df_content.drop_duplicates(subset=['title'])
    .set_index('title')[['movie_id', 'genres', 'year', 'imdb_id', 'tmdb_id']]
    .to_dict(orient='index')
)

offline_posters_count = (
    sum(1 for f in os.listdir(POSTERS_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp')))
    if os.path.isdir(POSTERS_DIR)
    else 0
)

# Sidebar
with st.sidebar:
    st.title("ℹ️ About the Project")
    st.markdown("""
    This **Hybrid Movie Recommendation Engine** combines:
    
    1. **Content-Based Filtering**:
       - Analyzes synopsis, genres, keywords, cast, and director using **TF-IDF**.
       - Incorporates sentiment polarity scores.
       - Computes **Cosine Similarity** between movie feature vectors.
    
    2. **Collaborative Filtering**:
       - Memory-based user-user interaction matrix.
       - Computes similarity across user rating vectors.
       - Predicts weighted ratings for unseen movies.
    
    3. **Hybrid Ensemble**:
       - Ensembles both recommendation scores to overcome cold start, sparsity, and diversity limitations.
    
    ---
    **Dataset Statistics**:
    - 🎬 **Total Movies**: {:,}
    - 🖼️ **Offline Posters**: {:,}
    - 👥 **Total Users**: {:,}
    - ⭐ **Total Ratings**: {:,}
    """.format(len(df_content), offline_posters_count, df_user['user_id'].nunique(), len(df_user)))

st.title('🎬 Personalized Hybrid Movie Recommender')
st.markdown(
    "Rate a few movies you have watched to get personalized recommendations "
    "tailored to your unique tastes using hybrid machine learning algorithms."
)

st.write("---")

# User inputs
st.subheader("⭐ Rate Your Movies")
number = st.slider('How many movies would you like to rate?', min_value=3, max_value=10, value=3, step=1)

options = df_content['title'].values.tolist()

# Popular defaults for initial dropdown selection
popular_defaults = [
    'Toy Story (1995)',
    'Matrix, The (1999)',
    'Forrest Gump (1994)',
    'Pulp Fiction (1994)',
    'Fight Club (1999)',
    'Star Wars: Episode IV - A New Hope (1977)',
    'Jurassic Park (1993)',
    'Silence of the Lambs, The (1991)',
    'Shawshank Redemption, The (1994)',
    'Braveheart (1995)'
]

# Resolve selected movies first so we can fetch their posters in parallel once
selected_titles = []
for i in range(number):
    key = f'movie_select_{i}'
    default_movie = popular_defaults[i] if i < len(popular_defaults) and popular_defaults[i] in options else options[i]
    current_val = st.session_state.get(key, default_movie)
    if current_val not in options:
        current_val = default_movie
    selected_titles.append(current_val)

selected_pairs = tuple(
    (str(movie_meta_map[t]['imdb_id']), movie_meta_map[t]['tmdb_id'])
    for t in selected_titles
    if t in movie_meta_map
)
selected_posters = get_posters_map(selected_pairs)

new_user_data = []
col_left, col_right = st.columns([1, 1])

for i in range(number):
    col = col_left if i % 2 == 0 else col_right
    with col:
        default_movie = popular_defaults[i] if i < len(popular_defaults) and popular_defaults[i] in options else options[i]
        default_index = options.index(default_movie)

        p_col, ctrl_col = st.columns([1, 3])
        with ctrl_col:
            st.markdown(f"**Movie #{i+1}**")
            movie = st.selectbox(
                f'Select Movie #{i+1}',
                options=options,
                index=default_index,
                key=f'movie_select_{i}',
                label_visibility='collapsed'
            )
            rating = st.select_slider(
                f'Rating for {movie}',
                options=[0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0],
                value=4.0,
                key=f'rating_slider_{i}',
                help=f"Select your rating for {movie}"
            )
        with p_col:
            meta = movie_meta_map.get(movie, {})
            imdb_id = str(meta.get('imdb_id', '')).strip()
            poster_src = selected_posters.get(imdb_id)
            if not poster_src and imdb_id:
                poster_src = get_posters_map(((imdb_id, meta.get('tmdb_id')),)).get(imdb_id)
            if poster_src:
                st.image(poster_src, width="stretch")
            else:
                render_poster_placeholder(movie)

        new_user_data.append((movie, rating))

st.write("")
top_n = st.selectbox("Number of recommendations to display:", [5, 10, 15, 20], index=1)

if st.button('🚀 Get Recommendations', type='primary', width="stretch"):
    # Check for duplicate movie selections
    movie_titles = [m for m, _ in new_user_data]
    if len(set(movie_titles)) < len(movie_titles):
        st.warning("⚠️ You selected some movies more than once. Please choose distinct movies for better recommendations.")

    # Deduplicate ratings (keep the latest rating if duplicates exist)
    new_user_dict = {m: r for m, r in new_user_data}

    if len(new_user_dict) < 3:
        st.error("Please rate at least 3 distinct movies.")
    else:
        with st.spinner('Analyzing preferences and computing hybrid recommendations...'):
            new_userId = int(df_user['user_id'].max()) + 1
            new_user = []
            for movie, rating in new_user_dict.items():
                meta = movie_meta_map.get(movie)
                if meta:
                    m_id = meta['movie_id']
                    m_genres = meta['genres']
                    m_year = meta['year']
                else:
                    m_id = 0
                    m_genres = ''
                    m_year = 0
                new_user.append({
                    'user_id': new_userId,
                    'rating': rating,
                    'movie_id': m_id,
                    'title': movie,
                    'genres': m_genres,
                    'year': m_year
                })

            df_new_user = pd.DataFrame(new_user).drop_duplicates()
            df_user_updated = pd.concat([df_user, df_new_user], ignore_index=True)

            # Create User-Item Matrix
            user_item = df_user_updated.pivot_table(values='rating', index='user_id', columns='title')

            # Normalize User-Item matrix
            norm_user_item = user_item.subtract(user_item.mean(axis=1), axis='rows')

            # User-User similarity matrix
            user_similarity = cosine_similarity(sparse.csr_matrix(norm_user_item.fillna(0)))
            df_user_sim = pd.DataFrame(user_similarity, index=user_item.index, columns=user_item.index)

            results = hybrid_recommender(
                user=new_userId,
                df_user=df_user_updated,
                df_content=df_content,
                df_content_sim=df_content_sim,
                df_user_sim=df_user_sim,
                norm_user_item=norm_user_item,
                top_n=top_n
            )

            if not results.empty and 'imdb_id' in results.columns:
                rec_pairs = tuple(
                    (str(row['imdb_id']), row.get('tmdb_id'))
                    for _, row in results.iterrows()
                )
                rec_posters = get_posters_map(rec_pairs)
                results['Poster'] = results['imdb_id'].astype(str).str.strip().map(rec_posters)
            else:
                results['Poster'] = None

            st.session_state['rec_results'] = results
            st.session_state['rec_rated_count'] = len(new_user_dict)
            st.session_state['rec_avg_rating'] = float(np.mean(list(new_user_dict.values())))

if 'rec_results' in st.session_state:
    results = st.session_state['rec_results']
    if results.empty:
        st.warning("Could not find suitable recommendations with the current ratings. Please try rating more movies!")
    else:
        st.write("---")
        st.subheader(f"✨ Top {len(results)} Recommended Movies For You")

        # Metrics summary
        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Movies Rated by You", st.session_state.get('rec_rated_count', 0))
        with m2:
            avg_user_rating = st.session_state.get('rec_avg_rating', 0.0)
            st.metric("Your Average Rating", f"{avg_user_rating:.1f} / 5.0")
        with m3:
            top_movie = results.iloc[0]['Movie Title']
            st.metric("Top Pick", top_movie)

        tab_cards, tab_table = st.tabs(["🎬 Poster Cards", "📊 Detailed Table"])

        with tab_cards:
            cols_per_row = 5
            for start_idx in range(0, len(results), cols_per_row):
                row_slice = results.iloc[start_idx:start_idx + cols_per_row]
                cols = st.columns(cols_per_row)
                for col, (_, movie_row) in zip(cols, row_slice.iterrows()):
                    with col:
                        poster_src = movie_row.get('Poster')
                        if pd.notna(poster_src) and poster_src:
                            st.image(poster_src, width="stretch")
                        else:
                            render_poster_placeholder(movie_row['Movie Title'])

                        st.markdown(f"**{movie_row['Movie Title']}**")
                        genres_str = str(movie_row['Genres']).replace('|', ' • ')
                        st.caption(genres_str)
                        imdb_val = movie_row.get('IMDb Rating', '-')
                        tmdb_val = movie_row.get('TMDb Rating', '-')
                        sim_val = movie_row.get('Similarity Score', '-')
                        st.markdown(f"⭐ IMDb: **{imdb_val}** | TMDb: **{tmdb_val}**")
                        st.caption(f"🎯 Match Score: {sim_val}")

        with tab_table:
            table_df = results.copy()
            if 'Poster' in table_df.columns:
                table_df['Poster'] = table_df['Poster'].map(to_table_image_src)
            display_cols = [
                c for c in ['Poster', 'Movie Title', 'Genres', 'IMDb Rating', 'TMDb Rating', 'Similarity Score']
                if c in table_df.columns
            ]
            st.dataframe(
                table_df[display_cols],
                width="stretch",
                hide_index=True,
                column_config={
                    "Poster": st.column_config.ImageColumn("Poster", width="small"),
                    "IMDb Rating": st.column_config.NumberColumn("IMDb Rating", format="%.1f ⭐"),
                    "TMDb Rating": st.column_config.NumberColumn("TMDb Rating", format="%.1f ⭐"),
                    "Similarity Score": st.column_config.NumberColumn("Similarity Score", format="%.3f"),
                }
            )
