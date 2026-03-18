import pandas as pd
import numpy as np
import re
import requests
import random
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from difflib import get_close_matches

OMDB_API_KEY = "e59f650b"

df = pd.read_csv("movies.csv")
df["title"] = df["title"].astype(str)
df["genres"] = df["genres"].astype(str)

def extract_year(t):
    m = re.search(r"\((\d{4})\)", t)
    return m.group(1) if m else "Unknown"

df["year"] = df["title"].apply(extract_year)
df["clean_title"] = df["title"].str.replace(r"\(\d{4}\)", "", regex=True).str.strip()
df["imdbId"] = df["imdbId"].astype(str).str.zfill(7)

df["combined"] = (
    df["clean_title"].str.replace(r"[^\w\s]", " ", regex=True)
    + " " + df["genres"] + " " + df["year"]
)

v = TfidfVectorizer(stop_words="english")
X = v.fit_transform(df["combined"])

knn = NearestNeighbors(n_neighbors=10, metric="cosine")
knn.fit(X)

def omdb(imdb_id):
    url = f"http://www.omdbapi.com/?i=tt{imdb_id}&apikey={OMDB_API_KEY}"
    try:
        d = requests.get(url).json()
        if d.get("Response") == "False":
            return "N/A", "N/A"
        return d.get("imdbRating", "N/A"), d.get("Poster", "N/A")
    except:
        return "N/A", "N/A"

def show(indices):
    for i, idx in enumerate(indices):
        r = df.iloc[idx]
        rating, poster = omdb(r["imdbId"])
        print(f"{i+1}. {r['title']}")
        print("   Genres:", r["genres"])
        print("   Rating:", rating)
        print("   Poster:", poster)
        print()

random_list = random.sample(range(len(df)), 10)
current = random_list
selected = []

def recommend():
    if len(selected) == 0:
        return random.sample(range(len(df)), 10)
    idxs = [df.index[df["movieId"] == x][0] for x in selected]
    vec = np.asarray(X[idxs].mean(axis=0)).reshape(1, -1)
    d, ind = knn.kneighbors(vec)
    return ind[0]

def search(q):
    q = q.lower()
    res = df[df["clean_title"].str.lower().str.contains(q) |
             df["year"].astype(str).str.contains(q)]
    if len(res) == 0:
        return []
    return list(res.index[:10])

print("Initial Recommendations:\n")
show(current)

while True:
    print("1 Search")
    print("2 Select Movie")
    print("3 Clear Search")
    print("4 Quit")
    c = input("Choice: ").strip()

    if c == "1":
        q = input("Search: ")
        s = search(q)
        current = s
        if len(s) == 0:
            print("No results.\n")
        else:
            print("\nSearch Results:\n")
            show(current)

    elif c == "2":
        if len(current) == 0:
            print("No movies to select.\n")
            continue

        t = input("Select by number or title: ").strip()

        if t.isdigit():
            n = int(t) - 1
            if n < 0 or n >= len(current):
                print("Invalid.\n")
                continue
            r = df.iloc[current[n]]
        else:
            close = get_close_matches(t, df["clean_title"].tolist(), n=1, cutoff=0.4)
            if len(close) == 0:
                print("Not found.\n")
                continue
            r = df[df["clean_title"] == close[0]].iloc[0]

        mid = int(r["movieId"])
        if mid not in selected:
            selected.append(mid)

        print("Selected Movies:")
        for x in selected:
            print(" -", df[df["movieId"] == x].iloc[0]["title"])
        print()

        current = recommend()
        print("Recommendations:\n")
        show(current)

    elif c == "3":
        current = random_list
        print("Restored Recommendations:\n")
        show(current)

    elif c == "4":
        break
    else:
        print("Invalid.\n")
