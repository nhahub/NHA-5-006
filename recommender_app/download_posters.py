"""
Download compressed movie poster thumbnails locally into recommender_app/posters/
for 100% offline usage in the Hybrid Movie Recommender app.
Resumable: already-downloaded posters are skipped automatically.
Uses MovieLens poster URL lists as a fast seed first, then fetches remaining posters
from IMDb with coordinated rate-limit (HTTP 429) handling and retries.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import os
import sys
import threading
import time
import pandas as pd
import requests
from requests.adapters import HTTPAdapter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from functions import (
    POSTERS_DIR,
    get_local_poster_path,
)

CONTENT_PATH = os.path.join(BASE_DIR, 'clean_content.csv')
HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
}
SEED_CSV_URLS = [
    'https://raw.githubusercontent.com/vectorsss/movielens_100k_1m_extension/master/data/ml-1m/movie_posters.csv',
    'https://raw.githubusercontent.com/babu-thomas/movielens-posters/master/movie_poster.csv',
]


class RateLimiter:
    """Thread-safe interval rate limiter with coordinated global cooldown on HTTP 429."""

    def __init__(self, requests_per_second=4.0):
        self.min_interval = 1.0 / max(requests_per_second, 0.5)
        self._lock = threading.Lock()
        self._next_allowed = 0.0
        self._cooldown_until = 0.0

    def wait(self):
        while True:
            with self._lock:
                now = time.monotonic()
                ready_at = max(self._next_allowed, self._cooldown_until)
                if now >= ready_at:
                    self._next_allowed = now + self.min_interval
                    return
                delay = ready_at - now
            time.sleep(min(delay, 2.0))

    def backoff(self, seconds):
        with self._lock:
            now = time.monotonic()
            target = now + seconds
            if target > self._cooldown_until:
                self._cooldown_until = target
                self._next_allowed = target
                return True
            return False


def load_seed_poster_urls(session):
    """Fetch pre-mapped MovieLens -> Amazon poster URLs to avoid unnecessary API lookups."""
    seed_map = {}
    for url in SEED_CSV_URLS:
        try:
            resp = session.get(url, headers=HEADERS, timeout=15)
            if resp.status_code == 200 and resp.text:
                df = pd.read_csv(io.StringIO(resp.text), names=['movie_id', 'poster_url'])
                for _, row in df.dropna().iterrows():
                    m_id = int(row['movie_id'])
                    p_url = str(row['poster_url']).strip()
                    if m_id not in seed_map and p_url.startswith('http'):
                        seed_map[m_id] = p_url
        except Exception:
            pass
    return seed_map


def save_image_from_url(img_url, target_path, session, timeout=8):
    """Download image bytes from URL and atomically write to target_path."""
    resp = session.get(img_url, headers=HEADERS, timeout=timeout)
    if resp.status_code == 200 and resp.content and len(resp.content) > 500:
        tmp_path = target_path + '.tmp'
        with open(tmp_path, 'wb') as f:
            f.write(resp.content)
        os.replace(tmp_path, target_path)
        return True
    return False


def fetch_imdb_suggestion_url(imdb_str, session, rate_limiter, width=200, timeout=8):
    """Fetch poster URL from IMDb suggestion JSON with coordinated 429 cooldown retries."""
    api_url = f'https://v3.sg.media-imdb.com/suggestion/{imdb_str[0]}/{imdb_str}.json'
    cooldown_schedule = [90, 120, 180, 240, 300, 300]

    for attempt in range(len(cooldown_schedule)):
        rate_limiter.wait()
        try:
            resp = session.get(api_url, headers=HEADERS, timeout=timeout)
            if resp.status_code == 200:
                items = resp.json().get('d', [])
                ordered = sorted(items, key=lambda x: x.get('id') != imdb_str)
                for item in ordered:
                    img = item.get('i', {}).get('imageUrl')
                    if img:
                        if img.endswith('._V1_.jpg') and width:
                            img = img[:-len('._V1_.jpg')] + f'._V1_SX{width}_.jpg'
                        return img
                return None
            if resp.status_code == 429:
                wait_sec = cooldown_schedule[attempt]
                if rate_limiter.backoff(wait_sec):
                    print(f'\n[Rate Limit 429] Pausing IMDb lookups for {wait_sec}s...', flush=True)
            elif resp.status_code >= 500:
                time.sleep(2)
            else:
                return None
        except Exception:
            time.sleep(1.5)
    return None


def download_single_poster(movie_id, imdb_id, seed_url, session, rate_limiter, posters_dir=POSTERS_DIR, width=200):
    """Download and save one movie poster thumbnail; returns ('skipped'|'ok'|'failed')."""
    if get_local_poster_path(imdb_id, posters_dir=posters_dir):
        return 'skipped'

    imdb_str = str(imdb_id).strip()
    if not imdb_str.startswith('tt'):
        return 'failed'

    target_path = os.path.join(posters_dir, f'{imdb_str}.jpg')

    # 1. Try seed URL first (fast CDN, doesn't hit IMDb JSON API)
    if seed_url:
        candidates = []
        if seed_url.endswith('..jpg') and width:
            candidates.append(seed_url[:-len('..jpg')] + f'._V1_SX{width}_.jpg')
        candidates.append(seed_url)
        for cand in candidates:
            try:
                if save_image_from_url(cand, target_path, session):
                    return 'ok'
            except Exception:
                pass

    # 2. Fetch live URL from IMDb suggestion endpoint with rate limiting
    img_url = fetch_imdb_suggestion_url(imdb_str, session, rate_limiter, width=width)
    if not img_url:
        return 'failed'

    for attempt in range(2):
        try:
            if save_image_from_url(img_url, target_path, session):
                return 'ok'
        except Exception:
            if attempt == 0:
                time.sleep(0.3)

    return 'failed'


def main():
    parser = argparse.ArgumentParser(description='Download movie posters for offline use.')
    parser.add_argument('--workers', type=int, default=6, help='Number of concurrent download threads.')
    parser.add_argument('--rps', type=float, default=4.0, help='Max IMDb JSON requests per second.')
    parser.add_argument('--width', type=int, default=200, help='Poster thumbnail width in pixels.')
    parser.add_argument('--limit', type=int, default=0, help='Optional limit for testing (0 = all movies).')
    args = parser.parse_args()

    os.makedirs(POSTERS_DIR, exist_ok=True)
    df_content = pd.read_csv(CONTENT_PATH, usecols=['movie_id', 'imdb_id'])
    df_content = df_content.drop_duplicates(subset=['imdb_id'])

    if args.limit > 0:
        df_content = df_content.head(args.limit)

    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=max(args.workers, 16), pool_maxsize=max(args.workers, 16))
    session.mount('https://', adapter)
    session.mount('http://', adapter)

    print('Loading seed poster URLs...', flush=True)
    seed_map = load_seed_poster_urls(session)
    print(f'Loaded {len(seed_map)} seed poster URLs.', flush=True)

    tasks = []
    skipped = 0
    for _, row in df_content.iterrows():
        imdb_id = str(row['imdb_id']).strip()
        if get_local_poster_path(imdb_id, posters_dir=POSTERS_DIR):
            skipped += 1
        else:
            m_id = int(row['movie_id'])
            tasks.append((m_id, imdb_id, seed_map.get(m_id)))

    # Process movies with seed URLs first so CDN downloads run before IMDb JSON lookups
    tasks.sort(key=lambda t: t[2] is None)

    total_movies = len(df_content)
    print(f'Total unique movies: {total_movies} | Already downloaded: {skipped} | Remaining: {len(tasks)}', flush=True)

    if not tasks:
        print('All posters are already downloaded!')
        session.close()
        return

    ok_count = 0
    fail_count = 0
    start_time = time.time()
    rate_limiter = RateLimiter(requests_per_second=args.rps)

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [
                executor.submit(
                    download_single_poster,
                    m_id,
                    im_id,
                    seed_url,
                    session,
                    rate_limiter,
                    POSTERS_DIR,
                    args.width,
                )
                for m_id, im_id, seed_url in tasks
            ]
            for idx, fut in enumerate(as_completed(futures), start=1):
                status = fut.result()
                if status == 'ok':
                    ok_count += 1
                elif status == 'skipped':
                    skipped += 1
                else:
                    fail_count += 1

                if idx % 200 == 0 or idx == len(tasks):
                    elapsed = time.time() - start_time
                    rate = idx / elapsed if elapsed > 0 else 0
                    eta = (len(tasks) - idx) / rate if rate > 0 else 0
                    print(
                        f'Progress: {idx}/{len(tasks)} | Saved: {ok_count} | Failed: {fail_count} '
                        f'| Speed: {rate:.1f}/s | ETA: {eta:.0f}s',
                        flush=True,
                    )
    finally:
        session.close()

    elapsed = time.time() - start_time
    print(f'\nFinished in {elapsed:.1f}s! Newly saved: {ok_count} | Previously present: {skipped} | Failed: {fail_count}')


if __name__ == '__main__':
    main()
