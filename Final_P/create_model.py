import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
import pickle
import os


def train_and_save_model():
    print("--- Memulai Proses Training Model (Hypertension) ---")
    dataset_path = "hypertension_dataset.csv"

    try:
        data = pd.read_csv(dataset_path)
        print(f"Dataset dari '{dataset_path}' berhasil dimuat.")
    except FileNotFoundError:
        print("File dataset tidak ditemukan!")
        return

    data = data.dropna()

    cat_cols = ['BP_History', 'Family_History', 'Exercise_Level', 'Smoking_Status']
    encoders = {}

    for col in cat_cols:
        le = LabelEncoder()
        data[col] = le.fit_transform(data[col])
        encoders[col] = le

    X = data[[
        'Salt_Intake',
        'Stress_Score',
        'BMI',
        'Exercise_Level',
        'Smoking_Status'
    ]]

    y = data['Has_Hypertension'].map({'No': 0, 'Yes': 1})

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model_hypertension = DecisionTreeClassifier(
        criterion='entropy',
        max_depth=5,
        class_weight='balanced',
        random_state=42
    )

    model_hypertension.fit(X_train, y_train)

    if not os.path.exists('kmodel1'):
        os.makedirs('kmodel1')

    with open('kmodel1/model_hypertension.pkl', 'wb') as file:
        pickle.dump({
            'model': model_hypertension,
            'encoders': encoders
        }, file)

    print("Model berhasil disimpan ke kmodel1/model_hypertension.pkl")


if __name__ == '__main__':
    train_and_save_model()