import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import pickle
import os

def train_and_save_kmeans():
    print("--- Memulai Proses Training KMeans (Student Score) ---")
    dataset_path = "studentscore.csv"

    try:
        data = pd.read_csv(dataset_path)
        print(f"Dataset dari '{dataset_path}' berhasil dimuat.")
    except FileNotFoundError:
        print("File dataset tidak ditemukan!")
        return

    print(data.head())

    data_clean = data.dropna()

    X = data_clean[['MathScore', 'ReadingScore', 'WritingScore']].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    number_k = 4
    random_value = 42
    kmeans_model = KMeans(
        n_clusters=number_k,
        random_state=random_value
    )

    kmeans_model.fit(X_scaled)

    if not os.path.exists("kmodel1"):
        os.makedirs("kmodel1")

    with open("kmodel1/kmeans_studentscore.pkl", "wb") as file:
        pickle.dump({
            "model": kmeans_model,
            "scaler": scaler
        }, file)

    print("Model KMeans berhasil disimpan di 'kmodel1/kmeans_studentscore.pkl'")

if __name__ == "__main__":
    train_and_save_kmeans()
