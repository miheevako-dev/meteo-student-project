import random
import sqlite3
import pickle
from pathlib import Path
from datetime import datetime

import numpy as np
from flask import Flask, jsonify, render_template

from sklearn.metrics import silhouette_score
from climate import climate_bp
from data_gen import generate_batch, random_batch_size

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "meteo.db"
MODEL_PATH = BASE_DIR / "model.pkl"

app = Flask(__name__)
app.register_blueprint(climate_bp, url_prefix="/api")


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def add_new_batch(n=None):
    """Генерирует новые показания и записывает их в history."""
    if n is None:
        n = random_batch_size()

    rows = generate_batch(n)

    conn = get_db()
    cur = conn.cursor()

    cur.executemany(
    "INSERT INTO history (Temperature, Humidity) VALUES (?, ?)",
    rows
    )

    conn.commit()
    conn.close()

    return rows


def save_log(version, status, inertia=None, silhouette=None):
    """Записывает результат обучения в SQLite."""
    conn = get_db()

    conn.execute(
        """
        INSERT INTO training_logs
        (timestamp, model_version, status, inertia, silhouette)
        VALUES (?, ?, ?, ?, ?)
        """,
        (
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            str(version),
            status,
            inertia,
            silhouette
        )
    )

    conn.commit()
    conn.close()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/train", methods=["POST"])
def train_model():
    version = 0

    try:
        # Загружаем существующую модель.
        with open(MODEL_PATH, "rb") as f:
            payload = pickle.load(f)

        model = payload["model"]
        version = int(payload["version"]) + 1

        # Генерируем новую порцию показаний.
        rows = add_new_batch()

        # Загружаем новые данные именно из SQLite.
        conn = get_db()

        data = conn.execute(
            """
            SELECT Temperature, Humidity
            FROM history
            ORDER BY id DESC
            LIMIT ?
            """,
            (len(rows),)
        ).fetchall()

        conn.close()

        X = np.array(
            [[row["Temperature"], row["Humidity"]] for row in data],
            dtype=float
        )

        # Продолжаем обучение существующей модели.
        model.partial_fit(X)

        # Рассчитываем показатели модели.
        labels = model.predict(X)
        inertia = float(model.inertia_)

        silhouette = None

        if 1 < len(set(labels)) < len(labels):
            silhouette = float(silhouette_score(X, labels))

        # Сохраняем обновлённую модель и новую версию.
        new_payload = {
            "model": model,
            "version": version
        }

        with open(MODEL_PATH, "wb") as f:
            pickle.dump(new_payload, f)

        # Записываем успешное обучение.
        save_log(
            version,
            "Успешно",
            inertia,
            silhouette
        )

        return jsonify({
            "success": True,
            "message": "Модель успешно дообучена!",
            "version": version,
            "inertia": inertia,
            "silhouette": silhouette
        })

    except Exception as e:
        # Записываем ошибку в журнал.
        try:
            save_log(
                version,
                "Ошибка: " + str(e)
            )
        except Exception:
            pass

        return jsonify({
            "success": False,
            "message": "Ошибка обучения: " + str(e)
        }), 500


@app.route("/api/training-logs", methods=["GET"])
def get_training_logs():
    """Возвращает последние записи журнала обучения."""
    conn = get_db()

    logs = conn.execute(
        """
        SELECT id, timestamp, model_version,
        status, inertia, silhouette
        FROM training_logs
        ORDER BY id DESC
        LIMIT 10
        """
    ).fetchall()

    conn.close()

    return jsonify([dict(row) for row in logs])


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )