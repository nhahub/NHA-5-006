# 🎬 CineMatch – Hybrid Movie Recommendation System

CineMatch is an end-to-end **Hybrid Movie Recommendation System** that combines **Content-Based Filtering** (TF-IDF + VADER sentiment analysis + Cosine Similarity) and **User-Based Collaborative Filtering** (mean-centered User-Item interaction matrix + User-User Cosine Similarity) to deliver personalized movie recommendations through an interactive **Streamlit** web application.

Developed as the graduation project for the **Digital Egypt Pioneers Initiative (DEPI) – AI & Data Science Track (Group NHA-5-006)**.

---

## 📌 Table of Contents

- [Project Overview](#-project-overview)
- [System Architecture Infographic](#-system-architecture-infographic)
- [Key Features](#-key-features)
- [Recommendation Methodology](#-recommendation-methodology)
- [Dataset & Data Pipeline](#-dataset--data-pipeline)
- [Exploratory Data Analysis Visuals](#-exploratory-data-analysis-visuals)
- [Technologies Used](#-technologies-used)
- [Project Structure](#-project-structure)
- [Installation & Setup](#-installation--setup)
- [Running the Application](#-running-the-application)
- [Project Documentation](#-project-documentation)
- [Team Members](#-team-members)
- [Future Improvements](#-future-improvements)
- [References](#-references)
- [License](#-license)

---

## 🎯 Project Overview

Movie streaming platforms host thousands of titles, making content discovery challenging without tailored personalization. Traditional single-paradigm recommenders suffer from well-known limitations:

- **Content-Based Filtering** alone can over-specialize and lack cross-genre serendipity.
- **Collaborative Filtering** alone struggles with data sparsity and the **cold-start problem** for new users or rarely rated titles.

CineMatch bridges both approaches in a unified hybrid pipeline:
1. **Content-Based Filtering:** Captures semantic and metadata similarity across genres, plot overviews, taglines, keywords, directors, lead cast, and sentiment polarity.
2. **Collaborative Filtering:** Captures latent taste patterns across 610 users and 100,836 ratings via mean-centered user-user similarity.
3. **Hybrid Ensemble:** Combines normalized content and collaborative scores to surface accurate, diverse, and contextually relevant Top-N recommendations—even for brand-new users rating just 3–10 movies in the app.

---

## 🖼️ System Architecture Infographic

![CineMatch Hybrid Recommendation System Infographic](infograph/DEPI%20CineMatch%20Hybrid%20Recommendation%20System%20Infographic.png)

---

## ✨ Key Features

- **Multi-Source Data Integration:** Merges **MovieLens Small** ratings/tags with **TMDb** metadata (overviews, taglines, keywords, cast, crew) and **IMDb** ratings/votes.
- **NLP Feature Engineering & Sentiment Analysis:** Cleans and lemmatizes text metadata into a unified `body` representation, enriched with **VADER** sentiment polarity scores (`sentiment_score`).
- **TF-IDF + Cosine Similarity Matrix:** Builds a movie-to-movie similarity matrix across **9,541** cleaned movies (and auto-computes & caches `movie_similarity_matrix.pkl` on first launch if missing).
- **Dynamic User-Based Collaborative Filtering:** Appends live user ratings from the UI to the User-Item matrix, mean-centers user vectors, and predicts scores from similar users.
- **Hybrid Scoring with Fallback Handling:** Ensembles content and collaborative scores (`(content_similarity + user_similarity) / 2`) with an outer-join fallback when overlap is sparse.
- **Interactive Streamlit Web App (`recommender_app/app.py`):**
  - Rate between **3 and 10 movies** (`0.5` to `5.0` stars) with popular defaults and instant search dropdowns.
  - Choose Top-N output size (`5`, `10`, `15`, or `20` recommendations).
  - Switch between **🎬 Poster Cards** (5-column grid with genres, IMDb/TMDb ratings, and match score) and **📊 Detailed Table** (with inline poster thumbnails).
  - **Offline-First Poster Resolution:** Uses locally cached thumbnails in `recommender_app/posters/` first (pre-downloadable via `download_posters.py`), with automatic online fallback & local caching via IMDb/TMDb (`functions.py`).

---

## 🧠 Recommendation Methodology

### 1. Content-Based Filtering (`code/2-Content-Based-Filtering.ipynb`)

Movie metadata is cleaned and consolidated into a single text feature (`body`) combining:
- Movie genres (with non-genre tags such as `IMAX` cleaned)
- Overview & tagline
- Keywords
- Director (joined as a single token so first/last names are not split)
- Top 4 billed cast members

**Pipeline:**
- Text normalization, stopword removal, and lemmatization.
- **TF-IDF Vectorization** (`min_df=1`, `max_df=0.85`).
- **VADER Sentiment Analysis** weighted at `0.2 * sentiment_score` and horizontally stacked (`scipy.sparse.hstack`) with the TF-IDF matrix.
- **Cosine Similarity** (`float32`) computed across all 9,541 movies.
- For a target user, similarity scores are aggregated over movies the user rated at or above their personal mean rating.

### 2. Collaborative Filtering (`code/3-Collaborative-Filtering.ipynb`)

User preferences are modeled from historical ratings:
- Construct a **User-Item Interaction Matrix** (`user_id` × `title`).
- Apply **mean-centering** per user to adjust for individual rating strictness/leniency.
- Compute **User-User Cosine Similarity**.
- Select neighbors above `similarity_threshold = 0.1` (falling back to the top 20 positively correlated users if none pass the threshold).
- Compute a similarity-weighted average of neighbor ratings on unseen movies.

### 3. Hybrid Recommendation Engine (`code/4-Hybrid-Recommendation-System.ipynb` & `recommender_app/functions.py`)

Both candidate lists are merged on `(title, genres)` (inner join, with outer-join fallback filling missing scores with `0` if the intersection is empty):

```python
similarity_score = (content_similarity + user_similarity) / 2
```

Results are ranked by `similarity_score` descending and returned with IMDb ratings, TMDb ratings, genres, and poster metadata.

---

## 📊 Dataset & Data Pipeline

CineMatch integrates three complementary data sources:

| Source | Purpose |
|---|---|
| **MovieLens Small** | User ratings (`100,836` ratings from `610` users across `9,742` raw movies), tags, and ID links |
| **TMDb Metadata** | Movie overviews, taglines, keywords, cast, directors, TMDb ratings & vote counts |
| **IMDb Ratings** | Supplemental IMDb ratings & vote counts |

After deduplicating titles, aligning identifiers, and merging metadata in `code/1-Data-Cleaning-EDA.ipynb`, the production app dataset consists of:

| File | Records / Size | Description |
|---|---|---|
| `recommender_app/clean_content.csv` | **9,541** movies (13 columns) | Cleaned metadata, `body` text, `sentiment_score`, `weighted_rating`, IMDb/TMDb IDs & scores |
| `recommender_app/ratings_title.csv` | **100,836** ratings (**610** users) | User ratings mapped to cleaned movie titles, genres, and release years |
| `recommender_app/posters/` *(gitignored)* | Up to **9,525** images | Optional local cache of compressed movie poster thumbnails indexed by `imdb_id` |

> **Note on Large/Raw Files:** Raw source datasets (`credits.csv`, `movies_metadata.csv`, `ratings.tsv`, `keywords.csv`, `movies.csv`, `ratings.csv`), the generated 728 MB `movie_similarity_matrix.pkl`, and the local `recommender_app/posters/` cache are excluded from Git via `.gitignore`. The Streamlit app automatically computes `recommender_app/movie_similarity_matrix.pkl` and fetches/caches posters on demand if not already downloaded.

---

## 📈 Exploratory Data Analysis Visuals

Visualizations generated during EDA and model analysis are stored in [`images/`](images/):

<details>
<summary>Click to view EDA & Similarity Plots</summary>

| Plot | Preview |
|---|---|
| **Rating Distribution** | ![Ratings Distribution](images/ratings.png) |
| **Average Rating** | ![Average Rating](images/average_rating.png) |
| **Ratings per Movie** | ![Ratings per Movie](images/ratings_per_movie.png) |
| **Genre Popularity** | ![Genre Popularity](images/genre_popularity.png) |
| **Genre Ratings** | ![Genre Ratings](images/genre_ratings.png) |
| **IMDb vs TMDb Ratings** | ![IMDb Ratings](images/imdb_ratings.png) |
| **VADER Sentiment Analysis** | ![Sentiment Analysis](images/sentiment_analysis.png) |

</details>

---

## 🛠 Technologies Used

| Technology | Role in CineMatch |
|---|---|
| **Python 3.10+** | Core programming language |
| **Pandas & NumPy** | Data cleaning, merging, and matrix operations |
| **SciPy** | Sparse matrix operations (`scipy.sparse`) |
| **Scikit-learn** | `TfidfVectorizer` and `cosine_similarity` |
| **NLTK (VADER & WordNet)** | Stopword removal, lemmatization, and sentiment polarity scoring |
| **Matplotlib & Seaborn** | Exploratory Data Analysis (EDA) visualizations |
| **Streamlit** | Interactive web application & UI |
| **Requests & BeautifulSoup4** | Poster URL resolution & local thumbnail caching |
| **Jupyter Notebook** | Data exploration, modeling, and evaluation workflows |

---

## 📁 Project Structure

```text
NHA-5-006/
│
├── code/                                      # End-to-end Jupyter notebooks
│   ├── 1-Data-Cleaning-EDA.ipynb              # Data integration, cleaning & EDA
│   ├── 2-Content-Based-Filtering.ipynb        # TF-IDF, VADER sentiment & cosine similarity
│   ├── 3-Collaborative-Filtering.ipynb        # User-Item matrix & user-based CF
│   └── 4-Hybrid-Recommendation-System.ipynb   # Hybrid ensemble & new-user evaluation
│
├── data/                                      # Processed intermediate datasets (large raw files gitignored)
│   ├── content.csv
│   ├── links.csv
│   ├── ratings_title.csv
│   └── tags.csv
│
├── images/                                    # EDA & evaluation plots
│   ├── average_rating.png
│   ├── CosineSimilarity.png
│   ├── genre_popularity.png
│   ├── genre_ratings.png
│   ├── imdb_ratings.png
│   ├── ratings.png
│   ├── ratings_per_genre.png
│   ├── ratings_per_movie.png
│   ├── sentiment_analysis.png
│   └── tmdb_ratings.png
│
├── infograph/                                 # Project summary infographic
│   └── DEPI CineMatch Hybrid Recommendation System Infographic.png
│
├── recommender_app/                           # Streamlit production application
│   ├── app.py                                 # Streamlit UI & recommendation workflow
│   ├── functions.py                           # Content, collaborative, hybrid & poster helpers
│   ├── download_posters.py                    # Multi-threaded CLI poster downloader
│   ├── clean_content.csv                      # Cleaned movie metadata (9,541 movies)
│   ├── ratings_title.csv                      # User rating history (100,836 ratings)
│   └── posters/                               # Local poster cache (gitignored; via download_posters.py)
│
├── CineMatch_Requirements_Gathering.pdf       # Requirements specification document
├── CineMatch_Literature_Review.pdf            # Literature review document
├── CineMatch_Project_Plan.pdf                 # Project plan & milestones document
├── requirements.txt                           # Python dependencies
├── run_app.bat                                # Windows one-click launcher
├── .gitignore
└── readme.md
```

---

## ⚙️ Installation & Setup

### Prerequisites

- **Python 3.10** or higher
- **Git**
- **pip**

### 1. Clone the Repository

```bash
git clone https://github.com/nhahub/NHA-5-006.git
cd NHA-5-006
```

### 2. Create & Activate a Virtual Environment

```bash
python -m venv .venv
```

**Windows (PowerShell / CMD):**

```powershell
.venv\Scripts\activate
```

**macOS / Linux:**

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🚀 Running the Application

### Option 1: Using Streamlit CLI (All Platforms)

```bash
streamlit run recommender_app/app.py
```

### Option 2: Windows One-Click Launcher

Double-click `run_app.bat` or run it from Command Prompt:

```cmd
run_app.bat
```

The app will open in your default browser (typically at `http://localhost:8501`).

> **First-Run Note:** If `recommender_app/movie_similarity_matrix.pkl` is not present locally, `app.py` automatically computes the TF-IDF + Sentiment cosine similarity matrix from `clean_content.csv` and saves it locally for faster subsequent startups.

### Optional: Pre-Downloading Offline Movie Posters

`recommender_app/posters/` is excluded from Git to keep the repository lightweight. While `app.py` automatically fetches and caches posters as you browse, you can pre-download all movie poster thumbnails locally for 100% offline use by running:

```bash
python recommender_app/download_posters.py --workers 6 --rps 4.0
```

---

## 📄 Project Documentation

Full project deliverables are included in the repository root:

- [`CineMatch_Requirements_Gathering.pdf`](CineMatch_Requirements_Gathering.pdf) – Stakeholder needs, functional & non-functional requirements.
- [`CineMatch_Literature_Review.pdf`](CineMatch_Literature_Review.pdf) – Review of content-based, collaborative, and hybrid recommender literature.
- [`CineMatch_Project_Plan.pdf`](CineMatch_Project_Plan.pdf) – Timeline, task breakdown, and architecture roadmap.

---

## 👥 Team Members

Developed by a team of five members as part of the **Digital Egypt Pioneers Initiative (DEPI) – AI & Data Science Track**:

### 1. Mohamed Salah Abozaid
**Role:** Data Engineering & Analysis
- **Responsibilities:** Data collection and integration across MovieLens, TMDb, and IMDb; data cleaning, deduplication, and Exploratory Data Analysis (EDA).
- **Main Deliverables:** Cleaned movie datasets, integrated ratings & metadata, and EDA notebook (`1-Data-Cleaning-EDA.ipynb`) with visualizations.

### 2. Ahmed Reda Fathy Salim
**Role:** Content-Based Filtering & NLP
- **Responsibilities:** Text preprocessing, feature engineering (`body`), TF-IDF vectorization, Cosine Similarity computation, and VADER sentiment analysis.
- **Main Deliverables:** Content-Based recommendation pipeline, movie similarity matrix, and `2-Content-Based-Filtering.ipynb`.

### 3. Mohamed Mahmmud Ibrahim Hamed Sakr
**Role:** Collaborative Filtering
- **Responsibilities:** User-Item interaction matrix construction, mean-centering normalization, User-User Cosine Similarity, and weighted rating prediction.
- **Main Deliverables:** Collaborative Filtering model and `3-Collaborative-Filtering.ipynb`.

### 4. Abdelrhman Abdelsamad Elessawy Abdelsamad
**Role:** Hybrid System & Evaluation
- **Responsibilities:** Designing and integrating the hybrid scoring engine combining content-based and collaborative filtering, cold-start evaluation, and Top-N testing.
- **Main Deliverables:** Hybrid recommendation logic and `4-Hybrid-Recommendation-System.ipynb`.

### 5. Mohamed Sayed Mahmoud Mohamed
**Role:** Streamlit Application & UI/UX
- **Responsibilities:** Building the interactive Streamlit application, poster cards & detailed table views, offline poster caching (`download_posters.py`), and app integration.
- **Main Deliverables:** `recommender_app/` (`app.py`, `functions.py`, `download_posters.py`) and `run_app.bat`.

---

## 🔮 Future Improvements

- Tune hybrid weighting dynamically based on user interaction density (e.g., higher content weight for cold-start users, higher collaborative weight for active users).
- Explore matrix factorization (SVD / ALS) and neural collaborative filtering models.
- Incorporate diversity and serendipity re-ranking (e.g., Maximal Marginal Relevance).
- Add genre, release-year, and minimum-rating filters directly in the Streamlit UI.
- Track offline ranking metrics (Precision@K, Recall@K, NDCG@K) across validation splits.

---

## 📚 References

1. Salton, G., & Buckley, C. (1988). Term-weighting approaches in automatic text retrieval. *Information Processing & Management, 24*(5), 513–523. https://doi.org/10.1016/0306-4573(88)90021-0
2. Sarwar, B., Karypis, G., Konstan, J., & Riedl, J. (2001). Item-based collaborative filtering recommendation algorithms. *Proceedings of the 10th International Conference on World Wide Web*. https://doi.org/10.1145/371920.372071
3. Burke, R. (2002). Hybrid recommender systems: Survey and experiments. *User Modeling and User-Adapted Interaction, 12*, 331–370. https://doi.org/10.1023/A:1021240730564
4. Hutto, C. J., & Gilbert, E. (2014). VADER: A parsimonious rule-based model for sentiment analysis of social media text. *Proceedings of the International AAAI Conference on Web and Social Media, 8*(1), 216–225. https://doi.org/10.1609/icwsm.v8i1.14550
5. GroupLens Research. MovieLens Datasets. https://grouplens.org/datasets/movielens/

---

## 📄 License

This project is developed for educational purposes as part of the **Digital Egypt Pioneers Initiative (DEPI) – AI & Data Science Track**.
