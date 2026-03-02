import pandas as pd
import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from cleaning_data import preprocess_data

raw_data=pd.read_csv("clean_data.csv")
data=preprocess_data(raw_data)

def content_based_recommendation(data, item_name, top_n=10):
    if item_name not in data['Name'].values:
        print(f"item '{item_name}' not found in the data.")
        return pd.DataFrame()
    
    tfidf_vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix_content = tfidf_vectorizer.fit_transform(data['Tags'])
    cosine_similarity_content = cosine_similarity(tfidf_matrix_content, tfidf_matrix_content)
