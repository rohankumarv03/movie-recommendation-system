# Movie Recommendation System

A content-based movie recommender with a FastAPI backend and a Streamlit frontend.

## Features
- Similar movies based on plot, genres, tagline, director and top 5 cast
- Partial-word and typo-tolerant search
- Home feeds (trending, popular, top rated, recent, latest) built from the dataset
- Posters and movie details from the OMDb API

## How it works
1. Overview, genres and tagline are cleaned (stopword removal, lemmatization).
2. Director and cast names are joined into single tokens and added to the text. The director counts twice.
3. The text is vectorised with TF-IDF (unigrams and bigrams).
4. Movies are ranked by cosine similarity.

## Tech stack
Python, pandas, scikit-learn, NLTK, FastAPI, Streamlit

## Run it locally
```bash
git clone <your-repo-url>
cd <repo-folder>
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```
Create a `.env` file with a free key from https://www.omdbapi.com/apikey.aspx
```
OMDB_API_KEY=your_key_here
```
Run all cells in `Movies.ipynb` once to create the model files, then start both servers in separate terminals:
```bash
python -m uvicorn main:app --reload
python -m streamlit run app.py
```
## Screenshots

### Home page
![Home page](home.png)

### Recommendations
![Movie recommendations](recommendations.png)
![More movie recommendations](recommendations2.png)
![](recommendations3.png)

## Data
Movie metadata comes from TMDB through the Kaggle dataset
[alanvourch/tmdb-movies-daily-updates](https://www.kaggle.com/datasets/alanvourch/tmdb-movies-daily-updates).
Posters and details come from [OMDb](https://www.omdbapi.com/). For personal, non-commercial use.
