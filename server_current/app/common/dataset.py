"""Общие для всех пакетов пути и версия датасета — единственное место, где задаётся DATASET_VERSION.

Импортируют: data_pipeline/config.py (сборка), trading_env/factory.py (среда), scripts, app.
Пакет common не импортирует ничего из проекта — так trading_env остаётся независимым от data_pipeline.
"""
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
RESULTS_DIR = DATA_DIR.parent / "results_direction_100k_2x"

# v1 — 41 признак; v2 — 43; v3 — те же 43, исправлены масштаб и приоритет преемников.
# v4 — train до 2020 включительно, val 2021–2023 (несколько рыночных режимов).
# Файлы v3 сохраняются для воспроизводимости прежнего эксперимента.
DATASET_VERSION = "v4"
FEATURES_PATH = DATA_DIR / f"features_{DATASET_VERSION}.parquet"
SCALER_PATH = DATA_DIR / f"scaler_{DATASET_VERSION}.json"
MANIFEST_PATH = DATA_DIR / f"manifest_{DATASET_VERSION}.json"

# Пороги рыночных режимов (analysis/regime.py) — производная от датасета, пересчитываются автоматически
REGIME_PATH = DATA_DIR / f"regimes_{DATASET_VERSION}.json"
