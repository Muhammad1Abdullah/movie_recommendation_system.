import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
import joblib

BASE_DIR=Path(__file__).resolve().parent
DATA_PATH=BASE_DIR/"data"/"messy_movies_dataset.csv"
CLEAN_PATH=BASE_DIR/"data"/"movies_clean.csv"

df=pd.read_csv(DATA_PATH)

print("Original Shape:",df.shape)
print("\nMissing Values Before Cleaning:")
print(df.isnull().sum())
print("\nDuplicate Rows Before Cleaning:",df.duplicated().sum())

df.columns=df.columns.str.strip().str.lower().str.replace(" ","_",regex=False)

df=df.drop_duplicates().reset_index(drop=True)

text_columns=["title","genre","country","language"]

for column in text_columns:
    df[column]=df[column].fillna("Unknown")
    df[column]=df[column].astype(str).str.strip()
    df[column]=df[column].str.replace(r"\s+"," ",regex=True)

for column in ["genre","country","language"]:
    df[column]=df[column].str.title()

numeric_columns=[
    "year",
    "rating",
    "votes",
    "runtime",
    "budget_m",
    "revenue_m"
]

for column in numeric_columns:
    df[column]=pd.to_numeric(df[column],errors="coerce")
    df[column]=df[column].fillna(df[column].median())

df["year"]=df["year"].clip(1900,2026)
df["rating"]=df["rating"].clip(0,10)
df["votes"]=df["votes"].clip(lower=0)
df["runtime"]=df["runtime"].clip(30,300)
df["budget_m"]=df["budget_m"].clip(lower=0)
df["revenue_m"]=df["revenue_m"].clip(lower=0)

df["profit_m"]=df["revenue_m"]-df["budget_m"]

df["rating_weight"]=df["rating"]*np.log1p(df["votes"])

df["content"]=(
    df["title"]+" "+
    df["genre"]+" "+
    df["genre"]+" "+
    df["country"]+" "+
    df["language"]
)

df=df.drop_duplicates(subset=["title"]).reset_index(drop=True)

df.to_csv(CLEAN_PATH,index=False)

print("\nCleaned Shape:",df.shape)
print("\nMissing Values After Cleaning:")
print(df.isnull().sum())
print("\nDuplicate Rows After Cleaning:",df.duplicated().sum())

vectorizer=TfidfVectorizer(
    stop_words="english",
    ngram_range=(1,2),
    min_df=2,
    max_features=10000
)

tfidf_matrix=vectorizer.fit_transform(df["content"])

print("\nTF-IDF Matrix Shape:",tfidf_matrix.shape)

similarity_matrix=cosine_similarity(tfidf_matrix)

recommendation_model=NearestNeighbors(
    metric="cosine",
    algorithm="brute",
    n_neighbors=11
)

recommendation_model.fit(tfidf_matrix)

joblib.dump(vectorizer,BASE_DIR/"tfidf_vectorizer.joblib")
joblib.dump(recommendation_model,BASE_DIR/"recommendation_model.joblib")
joblib.dump(similarity_matrix,BASE_DIR/"similarity_matrix.joblib")

def recommend_movies(movie_title,n=10):

    exact_match=df.index[
        df["title"].str.casefold()==movie_title.casefold()
    ].tolist()

    if exact_match:
        movie_index=exact_match[0]
    else:
        partial_match=df.index[
            df["title"].str.contains(
                movie_title,
                case=False,
                na=False
            )
        ].tolist()

        if not partial_match:
            print("Movie not found.")
            return pd.DataFrame()

        movie_index=partial_match[0]

    distances,indices=recommendation_model.kneighbors(
        tfidf_matrix[movie_index],
        n_neighbors=min(n+1,len(df))
    )

    recommendation_indices=indices[0][1:]
    recommendation_scores=1-distances[0][1:]

    recommendations=df.iloc[recommendation_indices][
        ["title","genre","year","rating","country","language"]
    ].copy()

    recommendations.insert(
        0,
        "similarity_score",
        np.round(recommendation_scores,4)
    )

    return recommendations.reset_index(drop=True)

def search_movie(movie_title):

    results=df[
        df["title"].str.contains(
            movie_title,
            case=False,
            na=False
        )
    ][
        ["title","genre","year","rating","country","language"]
    ]

    return results.reset_index(drop=True)

def top_movies(n=10):

    return df.sort_values(
        ["rating","votes"],
        ascending=False
    )[[
        "title",
        "genre",
        "year",
        "rating",
        "votes"
    ]].head(n).reset_index(drop=True)

if __name__=="__main__":

    print("\nTop Movies:")
    print(top_movies(10).to_string(index=False))

    print("\nSearch Results:")
    print(search_movie("Movie 100").head().to_string(index=False))

    print("\nRecommended Movies:")
    recommendations=recommend_movies("Movie 100",10)

    if not recommendations.empty:
        print(recommendations.to_string(index=False))
