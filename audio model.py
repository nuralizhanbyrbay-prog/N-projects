import os
import zipfile
import requests
import librosa
import numpy as np
import pandas as pd
import sounddevice as sd
import joblib
import warnings
import time
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler

# Полностью убираем предупреждения
warnings.filterwarnings("ignore")

MODEL_FILE = "final_audio_model.pkl"
SCALER_FILE = "final_scaler.pkl"
EXTRACT_DIR = "ESC-50-master"
FEATURES = ['rms', 'zcr', 'flatness', 'centroid', 'bandwidth']

def train_new_model():
    if not os.path.exists(EXTRACT_DIR):
        print(">>> Скачивание базы звуков...")
        r = requests.get("https://github.com/karolpiczak/ESC-50/archive/master.zip")
        with open("data.zip", "wb") as f: f.write(r.content)
        with zipfile.ZipFile("data.zip", 'r') as z: z.extractall(".")

    print(">>> Идет глубокое обучение (Ансамбль)...")
    audio_path = os.path.join(EXTRACT_DIR, "audio")
    files = [f for f in os.listdir(audio_path) if f.endswith('.wav')][:500]
    
    data = []
    for f in files:
        y, sr = librosa.load(os.path.join(audio_path, f), duration=3)
        feat = [
            np.mean(librosa.feature.rms(y=y)),
            np.mean(librosa.feature.zero_crossing_rate(y=y)),
            np.mean(librosa.feature.spectral_flatness(y=y)),
            np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)),
            np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))
        ]
        target = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
        data.append(feat + [target])

    df = pd.DataFrame(data, columns=FEATURES + ['target'])
    X_train, X_test, y_train, y_test = train_test_split(df[FEATURES], df['target'], test_size=0.2)
    
    scaler = StandardScaler()
    X_train_s = pd.DataFrame(scaler.fit_transform(X_train), columns=FEATURES)
    X_test_s = pd.DataFrame(scaler.transform(X_test), columns=FEATURES)
    
    model = StackingRegressor(
        estimators=[('xgb', XGBRegressor()), ('rf', RandomForestRegressor())],
        final_estimator=RidgeCV()
    )
    model.fit(X_train_s, y_train)
    
    # Сохраняем тестовые данные для проверки метрик даже после перезагрузки
    joblib.dump(model, MODEL_FILE)
    joblib.dump(scaler, SCALER_FILE)
    joblib.dump((X_test_s, y_test), "test_data.pkl") # Сохраняем проверочный набор
    
    return model, scaler, (X_test_s, y_test)

def start():
    print("\n" + "="*40)
    print("ИНИЦИАЛИЗАЦИЯ СИСТЕМЫ...")
    
    if os.path.exists(MODEL_FILE) and os.path.exists("test_data.pkl"):
        model = joblib.load(MODEL_FILE)
        scaler = joblib.load(SCALER_FILE)
        X_test_s, y_test = joblib.load("test_data.pkl")
    else:
        model, scaler, (X_test_s, y_test) = train_new_model()

    # Вывод метрик ПЕРЕД тестом
    preds = model.predict(X_test_s)
    print("\n" + "*"*15 + " МЕТРИКИ ТОЧНОСТИ " + "*"*15)
    print(f"R2 Score (Точность): {r2_score(y_test, preds):.4f}")
    print(f"MAE (Средняя ошибка): {mean_absolute_error(y_test, preds):.2f} Гц")
    print("*"*48 + "\n")

    print("СИСТЕМА ГОТОВА К РАБОТЕ!")
    print("Нажми Enter для записи. Для выхода нажми Ctrl+C.")

    try:
        while True:
            # Ждем ввода, игнорируя всё, что было в буфере
            input("\n>>> Нажми [ENTER] чтобы начать запись (3 сек)...")
            
            fs = 22050
            print("ЗАПИСЬ...")
            recording = sd.rec(int(3 * fs), samplerate=fs, channels=1)
            sd.wait()
            
            print("АНАЛИЗ...")
            y = recording.flatten()
            f_input = [[
                np.mean(librosa.feature.rms(y=y)),
                np.mean(librosa.feature.zero_crossing_rate(y=y)),
                np.mean(librosa.feature.spectral_flatness(y=y)),
                np.mean(librosa.feature.spectral_centroid(y=y, sr=fs)),
                np.mean(librosa.feature.spectral_bandwidth(y=y, sr=fs))
            ]]
            
            # Предсказание без варнингов
            f_df = pd.DataFrame(f_input, columns=FEATURES)
            f_scaled = scaler.transform(f_df)
            res = model.predict(f_scaled)[0]
            
            print(f"\nРЕЗУЛЬТАТ: {res:.2f} Гц")
            print("СТАТУС:", "ВЫСОКИЙ (Шум/Свист)" if res > 4500 else "НИЗКИЙ (Голос/Бас)")
            print("-" * 40)
            
            # Пауза, чтобы не было "склейки" вводов
            time.sleep(0.3)

    except KeyboardInterrupt:
        print("\n\nПрограмма остановлена пользователем.")

if __name__ == "__main__":
    start()