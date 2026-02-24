from flask import Flask, render_template, request, redirect, session
import pickle
import numpy as np
import json
import os

app = Flask(__name__)
app.secret_key = "supersecretkey"

USERS_FILE = "users.json"

def load_users():
    if not os.path.exists(USERS_FILE):
        with open(USERS_FILE, "w") as f:
            json.dump({}, f)
    with open(USERS_FILE, "r") as f:
        return json.load(f)

def save_users(users):
    with open(USERS_FILE, "w") as f:
        json.dump(users, f, indent=4)

with open("kmodel1/model_hypertension.pkl", "rb") as f:
    hypertension_bundle = pickle.load(f)

hypertension_model = hypertension_bundle["model"]

with open("kmodel1/kmeans_studentscore.pkl", "rb") as f:
    kmeans_bundle = pickle.load(f)

kmeans_model = kmeans_bundle["model"]
scaler = kmeans_bundle["scaler"]

@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        users = load_users()
        username = request.form["username"]
        password = request.form["password"]

        if username in users and users[username] == password:
            session["user"] = username
            return redirect("/menu")

    return render_template("login.html")


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        users = load_users()
        username = request.form["username"]
        password = request.form["password"]

        if username not in users:
            users[username] = password
            save_users(users)
            return redirect("/")

    return render_template("signup.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect("/")

@app.route("/menu")
def menu():
    if "user" not in session:
        return redirect("/")
    return render_template("menu.html")

@app.route("/deployment1", methods=["GET", "POST"])
def deployment1():
    if "user" not in session:
        return redirect("/")

    result = None

    if request.method == "POST":
        features = [
            float(request.form["salt"]),
            float(request.form["stress"]),
            float(request.form["bmi"]),
            int(request.form["exercise"]),
            int(request.form["smoking"])
        ]

        prediction = hypertension_model.predict([features])[0]
        result = "Has Hypertension" if prediction == 1 else "No Hypertension"

    return render_template("dt.html", result=result)

@app.route("/deployment2", methods=["GET", "POST"])
def deployment2():
    if "user" not in session:
        return redirect("/")

    cluster = None

    if request.method == "POST":
        scores = np.array([[
            float(request.form["math"]),
            float(request.form["reading"]),
            float(request.form["writing"])
        ]])

        scaled = scaler.transform(scores)
        cluster = int(kmeans_model.predict(scaled)[0])

    return render_template("nhc.html", cluster=cluster)

if __name__ == "__main__":
    app.run(debug=True)
