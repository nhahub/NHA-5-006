import base64
from concurrent.futures import ThreadPoolExecutor
import os
import re
import numpy as np
import pandas as pd
import requests

APP_DIR = os.path.dirname(os.path.abspath(__file__))
POSTERS_DIR = os.path.join(APP_DIR, 'posters')

_DEFAULT_HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
}


def get_local_poster_path(imdb_id, posters_dir=POSTERS_DIR):
    """Return the local poster file path if it exists on disk, else None."""
    imdb_str = str(imdb_id).strip() if pd.notna(imdb_id) else ''
    if not imdb_str or not imdb_str.startswith('tt'):
        return None
    for ext in ('.jpg', '.jpeg', '.png', '.webp'):
        candidate = os.path.join(posters_dir, f'{imdb_str}{ext}')
        if os.path.isfile(candidate) and os.path.getsize(candidate) > 0:
            return candidate
    return None


def local_image_to_data_uri(image_path):
    """Convert a local image file to a base64 data URI for Streamlit ImageColumn."""
    if not image_path or not os.path.isfile(image_path):
        return None
    ext = os.path.splitext(image_path)[1].lower().lstrip('.')
    mime = 'jpeg' if ext in ('jpg', 'jpeg', '') else ext
    try:
        with open(image_path, 'rb') as f:
            encoded = base64.b64encode(f.read()).decode('ascii')
        return f'data:image/{mime};base64,{encoded}'
    except Exception:
        return None


def fetch_movie_poster_url(imdb_id, tmdb_id=None, session=None, timeout=6, width=200):
    """
    Fetch the live movie poster URL using IMDb suggestion JSON endpoint,
    with an optional fallback to the TMDb movie page og:image meta tag.
    Returns None if no poster can be retrieved.
    """
    http = session or requests
    imdb_str = str(imdb_id).strip() if pd.notna(imdb_id) else ''

    if imdb_str and imdb_str.startswith('tt'):
        try:
            url = f'https://v3.sg.media-imdb.com/suggestion/{imdb_str[0]}/{imdb_str}.json'
            resp = http.get(url, headers=_DEFAULT_HEADERS, timeout=timeout)
            if resp.status_code == 200:
                items = resp.json().get('d', [])
                ordered = sorted(items, key=lambda x: x.get('id') != imdb_str)
                for item in ordered:
                    img = item.get('i', {}).get('imageUrl')
                    if img:
                        if img.endswith('._V1_.jpg') and width:
                            img = img[:-len('._V1_.jpg')] + f'._V1_SX{width}_.jpg'
                        return img
        except Exception:
            pass

    if pd.notna(tmdb_id):
        try:
            tmdb_int = int(float(tmdb_id))
            tmdb_url = f'https://www.themoviedb.org/movie/{tmdb_int}'
            resp = http.get(tmdb_url, headers=_DEFAULT_HEADERS, timeout=timeout)
            if resp.status_code == 200:
                match = re.search(
                    r'<meta[^>]+property=["\']og:image["\'][^>]+content=["\']([^"\']+)["\']',
                    resp.text
                )
                if match:
                    return match.group(1)
        except Exception:
            pass

    return None


def fetch_movie_poster(imdb_id, tmdb_id=None, session=None, timeout=6, posters_dir=POSTERS_DIR, save_local=True):
    """
    Get a movie poster preferring the local offline file in `posters_dir`.
    If not found locally, fetches online and optionally saves it locally for offline use.
    Returns a local file path (when stored locally), a URL (if save failed), or None.
    """
    local_path = get_local_poster_path(imdb_id, posters_dir=posters_dir)
    if local_path:
        return local_path

    img_url = fetch_movie_poster_url(imdb_id, tmdb_id=tmdb_id, session=session, timeout=timeout, width=250)
    if not img_url:
        return None

    if save_local:
        imdb_str = str(imdb_id).strip()
        if imdb_str.startswith('tt'):
            try:
                os.makedirs(posters_dir, exist_ok=True)
                http = session or requests
                img_resp = http.get(img_url, headers=_DEFAULT_HEADERS, timeout=timeout)
                if img_resp.status_code == 200 and img_resp.content:
                    target_path = os.path.join(posters_dir, f'{imdb_str}.jpg')
                    with open(target_path, 'wb') as f:
                        f.write(img_resp.content)
                    return target_path
            except Exception:
                pass

    return img_url


def fetch_posters_batch(movie_ids, posters_dir=POSTERS_DIR, save_local=True):
    """
    Resolve poster sources (local paths first, online fetch + local cache fallback)
    for a list of (imdb_id, tmdb_id) pairs.
    Returns a dict mapping str(imdb_id) -> local path or URL (or None).
    """
    if not movie_ids:
        return {}

    results = {}
    missing_pairs = []
    seen = set()

    for imdb_id, tmdb_id in movie_ids:
        key = str(imdb_id).strip()
        if not key or key in seen:
            continue
        seen.add(key)
        local_path = get_local_poster_path(key, posters_dir=posters_dir)
        if local_path:
            results[key] = local_path
        else:
            missing_pairs.append((key, tmdb_id))

    if missing_pairs:
        with requests.Session() as session:
            def _worker(pair):
                im_id, tm_id = pair
                return im_id, fetch_movie_poster(
                    im_id,
                    tm_id,
                    session=session,
                    posters_dir=posters_dir,
                    save_local=save_local,
                )

            with ThreadPoolExecutor(max_workers=8) as executor:
                for im_id, poster_src in executor.map(_worker, missing_pairs):
                    results[im_id] = poster_src

    return results


def get_content_similar_movies(user, df_user, df_content, df_content_sim):
    """
    Find content-similar movies based on user's highest rated movies.
    Uses TF-IDF + Sentiment analysis similarity matrix.
    """
    user_id_col = 'user_id' if 'user_id' in df_user.columns else 'userId'
    user_data = df_user[df_user[user_id_col] == user]
    if user_data.empty:
        return pd.DataFrame(columns=['title', 'genres', 'content_similarity'])

    user_watched_movies = user_data['title'].values
    user_mean_rating = user_data['rating'].mean()

    # Movies rated at or above user's mean rating
    user_movies = [
        m for m in user_watched_movies
        if user_data.loc[user_data['title'] == m, 'rating'].values[0] >= user_mean_rating
    ]
    if not user_movies:
        user_movies = list(user_watched_movies)

    valid_cols = [m for m in user_movies if m in df_content_sim.columns]
    if valid_cols:
        unseen = ~df_content_sim.index.isin(user_watched_movies)
        sim_scores = df_content_sim.loc[unseen, valid_cols].sum(axis=1)
        content_rec = (
            sim_scores.rename('content_similarity')
            .reset_index()
            .rename(columns={'index': 'title'})
        )
    else:
        content_rec = pd.DataFrame(columns=['title', 'content_similarity'])

    return (
        pd.merge(df_content[['title', 'genres']], content_rec, on='title', how='inner')
        .sort_values(by='content_similarity', ascending=False)
    )


def get_user_similar_movies(user, similarity_threshold, df_user_sim, norm_user_item, df_content):
    """
    Find movies watched by similar users using collaborative filtering.
    """
    if user not in df_user_sim.columns:
        return pd.DataFrame(columns=['title', 'genres', 'year', 'user_similarity'])

    sim_scores = df_user_sim[user].drop(index=user, errors='ignore')
    similar_users = sim_scores[sim_scores > similarity_threshold].sort_values(ascending=False)

    if similar_users.empty:
        similar_users = sim_scores[sim_scores > 0].sort_values(ascending=False)[:20]

    if similar_users.empty:
        return pd.DataFrame(columns=['title', 'genres', 'year', 'user_similarity'])

    target_user_movies = norm_user_item[norm_user_item.index == user].dropna(axis=1, how='all')
    similar_user_movies = norm_user_item[norm_user_item.index.isin(similar_users.index)].dropna(axis=1, how='all').copy()

    # Drop movies already watched by the target user
    cols_to_drop = [col for col in target_user_movies.columns if col in similar_user_movies.columns]
    if cols_to_drop:
        similar_user_movies = similar_user_movies.drop(columns=cols_to_drop)

    if similar_user_movies.empty or similar_user_movies.shape[1] == 0:
        return pd.DataFrame(columns=['title', 'genres', 'year', 'user_similarity'])

    weights = similar_users.loc[similar_user_movies.index]
    valid_mask = similar_user_movies.notna()
    weighted_sum = similar_user_movies.fillna(0).T.dot(weights)
    weight_sum = valid_mask.T.dot(weights).replace(0, np.nan)
    movie_score_series = (weighted_sum / weight_sum).dropna()

    if movie_score_series.empty:
        return pd.DataFrame(columns=['title', 'genres', 'year', 'user_similarity'])

    movie_score = (
        movie_score_series.rename('user_similarity')
        .reset_index()
        .rename(columns={'index': 'title'})
    )
    user_rec = pd.merge(
        df_content[['title', 'genres', 'year']],
        movie_score[['title', 'user_similarity']],
        on='title',
        how='inner'
    )
    return user_rec.sort_values(by=['user_similarity', 'year'], ascending=False)


def hybrid_recommender(user, df_user, df_content, df_content_sim, df_user_sim, norm_user_item, top_n=10):
    """
    Generate hybrid recommendations combining content-based and collaborative filtering.
    """
    content_recs = get_content_similar_movies(user, df_user, df_content, df_content_sim)
    user_recs = get_user_similar_movies(user, 0.1, df_user_sim, norm_user_item, df_content)

    content_user_scores = pd.merge(content_recs, user_recs, on=['title', 'genres'], how='inner')
    if content_user_scores.empty:
        content_user_scores = pd.merge(content_recs, user_recs, on=['title', 'genres'], how='outer')
        content_user_scores['content_similarity'] = content_user_scores['content_similarity'].fillna(0)
        content_user_scores['user_similarity'] = content_user_scores['user_similarity'].fillna(0)

    content_user_scores['similarity_score'] = (
        content_user_scores['content_similarity'] + content_user_scores['user_similarity']
    ) / 2
    top_scores = content_user_scores.sort_values(by='similarity_score', ascending=False)[:top_n]

    meta_cols = ['title', 'genres', 'imdb_rating', 'tmdb_rating']
    for extra_col in ('imdb_id', 'tmdb_id'):
        if extra_col in df_content.columns:
            meta_cols.append(extra_col)

    recommendations = pd.merge(
        df_content[meta_cols],
        top_scores[['title', 'similarity_score']],
        on='title'
    )
    recommendations.rename(
        columns={
            'title': 'Movie Title',
            'genres': 'Genres',
            'imdb_rating': 'IMDb Rating',
            'tmdb_rating': 'TMDb Rating',
            'similarity_score': 'Similarity Score'
        },
        inplace=True
    )

    # Clean formatting
    recommendations['Similarity Score'] = recommendations['Similarity Score'].round(3)
    if 'IMDb Rating' in recommendations.columns:
        recommendations['IMDb Rating'] = recommendations['IMDb Rating'].round(1)
    if 'TMDb Rating' in recommendations.columns:
        recommendations['TMDb Rating'] = recommendations['TMDb Rating'].round(1)

    return recommendations.sort_values(by='Similarity Score', ascending=False).reset_index(drop=True)
