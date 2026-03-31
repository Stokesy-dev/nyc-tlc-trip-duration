"""
Chunked Training Pipeline — NYC TLC Trip Duration Prediction
=============================================================
Designed for datasets that DON'T fit in RAM.

Strategy
--------
  1. Stream parquet in row-group chunks via pyarrow.
  2. Engineer features per-chunk (stateless transforms).
  3. Train LightGBM incrementally using `init_model` warm-starting.
  4. Evaluate on a held-out validation parquet.
  5. Serialize model + metadata for inference.

On the real dataset (~3 M rows / month):
  - Set CHUNK_SIZE = 200_000 for a 16 GB machine.
  - Run across multiple monthly files for multi-month training.
"""

from __future__ import annotations
import os, sys, time, json, pickle, warnings
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# Local modules
sys.path.insert(0, str(Path(__file__).parent))
from feature_engineering import build_features, build_target, get_feature_names

warnings.filterwarnings("ignore", category=UserWarning)

# ── Config ─────────────────────────────────────────────────────────────────────

CHUNK_SIZE   = 50_000          # rows per training pass (↑ for real data)
RANDOM_STATE = 42
OUTPUT_DIR   = Path("models")

LGB_PARAMS = {
    "objective":        "regression",
    "metric":           "rmse",
    "learning_rate":    0.05,
    "num_leaves":       127,
    "max_depth":        -1,
    "min_child_samples":50,
    "feature_fraction": 0.80,
    "bagging_fraction": 0.80,
    "bagging_freq":     5,
    "reg_alpha":        0.1,
    "reg_lambda":       0.1,
    "n_jobs":           -1,
    "verbose":         -1,
    "seed":             RANDOM_STATE,
}

NUM_BOOST_ROUND_PER_CHUNK = 50   # boosting rounds added per chunk
VALID_FRACTION            = 0.15  # held-out rows per chunk for early stopping


# ── Parquet streaming ──────────────────────────────────────────────────────────

def stream_parquet_chunks(parquet_path: str,
                          chunk_size: int = CHUNK_SIZE) -> Iterator[pd.DataFrame]:
    """
    Yield DataFrames of ~chunk_size rows from a parquet file.
    Uses row-group iteration — memory-efficient even for 10+ GB files.
    On the real TLC dataset, one monthly parquet ≈ 600 MB / ~3 M rows.
    """
    pf   = pq.ParquetFile(parquet_path)
    buf  = []
    buf_rows = 0

    for rg_idx in range(pf.num_row_groups):
        table  = pf.read_row_group(rg_idx)
        batch  = table.to_pandas()
        buf.append(batch)
        buf_rows += len(batch)

        if buf_rows >= chunk_size:
            chunk    = pd.concat(buf, ignore_index=True)
            buf      = []
            buf_rows = 0
            yield chunk

    if buf:                          # flush remainder
        yield pd.concat(buf, ignore_index=True)


# ── Feature / target preparation ──────────────────────────────────────────────

def prepare_chunk(chunk: pd.DataFrame, feature_cols: list[str]):
    """
    Apply feature engineering + target extraction to one chunk.
    Returns (X_df, y_series) after filtering outlier durations.
    """
    feats_df          = build_features(chunk)
    y_log, valid_mask = build_target(chunk)

    feats_df = feats_df[valid_mask]
    y_log    = y_log[valid_mask]

    # Align to canonical column list; fill any missing with 0
    for col in feature_cols:
        if col not in feats_df.columns:
            feats_df[col] = 0
    feats_df = feats_df[feature_cols]

    return feats_df, y_log


# ── Incremental LightGBM training ─────────────────────────────────────────────

class IncrementalLGBM:
    """
    Wraps LightGBM for chunk-by-chunk warm-start training.

    Each call to .train_on_chunk() adds `num_boost_round` new trees
    to the existing ensemble via `init_model`, so the model improves
    continuously without ever holding more than one chunk in RAM.
    """

    def __init__(self, params: dict, feature_cols: list[str]):
        self.params       = params.copy()
        self.feature_cols = feature_cols
        self.model: Optional[lgb.Booster] = None
        self.chunk_count  = 0
        self.history: list[dict] = []

    def train_on_chunk(self,
                       X: pd.DataFrame,
                       y: pd.Series,
                       num_boost_round: int = NUM_BOOST_ROUND_PER_CHUNK):
        """Add `num_boost_round` trees trained on this chunk."""
        X_tr, X_val, y_tr, y_val = train_test_split(
            X, y, test_size=VALID_FRACTION,
            random_state=RANDOM_STATE + self.chunk_count
        )

        dtrain = lgb.Dataset(X_tr, label=y_tr)
        dvalid = lgb.Dataset(X_val, label=y_val, reference=dtrain)

        callbacks = [lgb.log_evaluation(period=-1)]   # silence per-round output

        self.model = lgb.train(
            self.params,
            dtrain,
            num_boost_round       = num_boost_round,
            valid_sets            = [dvalid],
            callbacks             = callbacks,
            init_model            = self.model,        # warm start
        )

        # Quick eval on validation split
        preds    = self.model.predict(X_val)
        val_rmse = mean_squared_error(y_val, preds) ** 0.5
        val_mae  = mean_absolute_error(y_val, preds)

        self.chunk_count += 1
        self.history.append({
            "chunk":       self.chunk_count,
            "n_train":     len(X_tr),
            "n_valid":     len(X_val),
            "val_rmse_log": round(val_rmse, 4),
            "val_mae_log":  round(val_mae, 4),
        })
        return val_rmse

    def predict_seconds(self, X: pd.DataFrame) -> np.ndarray:
        """Predict trip duration in seconds (inverse log1p transform)."""
        log_pred = self.model.predict(X)
        return np.expm1(log_pred)

    def feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        if self.model is None:
            raise RuntimeError("Model not trained yet.")
        imp = pd.DataFrame({
            "feature":    self.feature_cols,
            "importance": self.model.feature_importance(importance_type="gain"),
        }).sort_values("importance", ascending=False).head(top_n)
        return imp


# ── Evaluation helper ──────────────────────────────────────────────────────────

def evaluate_on_parquet(model: IncrementalLGBM,
                        parquet_path: str,
                        feature_cols: list[str]) -> dict:
    """Stream a held-out parquet file, collect predictions, compute metrics."""
    all_true, all_pred = [], []

    for chunk in stream_parquet_chunks(parquet_path):
        X, y_log = prepare_chunk(chunk, feature_cols)
        if len(X) == 0:
            continue
        pred_log = model.model.predict(X)
        all_true.extend(y_log.tolist())
        all_pred.extend(pred_log.tolist())

    y_true = np.array(all_true)
    y_pred = np.array(all_pred)

    # Metrics in log space
    rmse_log = float(mean_squared_error(y_true, y_pred) ** 0.5)
    mae_log  = float(mean_absolute_error(y_true, y_pred))
    r2_log   = float(r2_score(y_true, y_pred))

    # Metrics in original seconds space
    y_true_s = np.expm1(y_true)
    y_pred_s = np.expm1(y_pred)
    rmse_s   = float(mean_squared_error(y_true_s, y_pred_s) ** 0.5)
    mae_s    = float(mean_absolute_error(y_true_s, y_pred_s))

    return {
        "n_samples":   len(y_true),
        "rmse_log":    round(rmse_log, 4),
        "mae_log":     round(mae_log, 4),
        "r2_log":      round(r2_log, 4),
        "rmse_seconds":round(rmse_s, 1),
        "mae_seconds": round(mae_s, 1),
        "mae_minutes": round(mae_s / 60, 2),
    }


# ── Main training driver ───────────────────────────────────────────────────────

def train(train_parquet: str,
          val_parquet:   Optional[str] = None,
          chunk_size:    int           = CHUNK_SIZE) -> IncrementalLGBM:
    """
    Full training loop.

    For REAL TLC data, call this with:
        train_parquet = "yellow_tripdata_2024-01.parquet"
    or loop over multiple monthly files and call train_on_chunk() for each.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    feature_cols = [c for c in get_feature_names()
                    if c in build_features(
                        pd.DataFrame({
                            "tpep_pickup_datetime": ["2024-01-15 08:30:00"],
                            "PULocationID": [161],
                            "DOLocationID": [229],
                            "passenger_count": [1],
                            "trip_distance": [2.5],
                            "RatecodeID": [1],
                            "VendorID": [1],
                            "congestion_surcharge": [2.5],
                        })
                    ).columns]

    model = IncrementalLGBM(LGB_PARAMS, feature_cols)

    print("=" * 60)
    print("  NYC TLC Trip Duration — Incremental LightGBM Training")
    print("=" * 60)

    t_start = time.time()
    for chunk_idx, chunk in enumerate(
        stream_parquet_chunks(train_parquet, chunk_size=chunk_size), start=1
    ):
        X, y = prepare_chunk(chunk, feature_cols)
        if len(X) < 100:
            continue
        val_rmse = model.train_on_chunk(X, y)
        rec = model.history[-1]
        print(f"  Chunk {rec['chunk']:>3} | "
              f"rows={rec['n_train']:>6,} | "
              f"val_rmse={rec['val_rmse_log']:.4f} | "
              f"val_mae={rec['val_mae_log']:.4f}")

    elapsed = time.time() - t_start
    print(f"\n✓ Training done in {elapsed:.1f}s | "
          f"Total chunks: {model.chunk_count} | "
          f"Total trees: {model.model.num_trees()}")

    # ── Feature importance ─────────────────────────────────────────────────────
    print("\n── Top 15 Features by Gain ──────────────────────────────────")
    imp = model.feature_importance(top_n=15)
    for _, row in imp.iterrows():
        bar = "█" * int(row["importance"] / imp["importance"].max() * 30)
        print(f"  {row['feature']:<25} {bar}")

    # ── Validation set eval ────────────────────────────────────────────────────
    if val_parquet and Path(val_parquet).exists():
        print("\n── Validation Metrics ──────────────────────────────────────")
        metrics = evaluate_on_parquet(model, val_parquet, feature_cols)
        for k, v in metrics.items():
            print(f"  {k:<20} {v}")

    # ── Persist ───────────────────────────────────────────────────────────────
    model_path = OUTPUT_DIR / "lgbm_trip_duration.txt"
    meta_path  = OUTPUT_DIR / "model_meta.json"

    model.model.save_model(str(model_path))

    meta = {
        "feature_cols":  feature_cols,
        "lgb_params":    LGB_PARAMS,
        "chunk_size":    chunk_size,
        "num_trees":     model.model.num_trees(),
        "training_history": model.history,
        "elapsed_seconds": round(elapsed, 1),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n✓ Model saved → {model_path}")
    print(f"✓ Meta  saved → {meta_path}")

    return model


if __name__ == "__main__":
    import sys
    parquet = sys.argv[1] if len(sys.argv) > 1 else "data/yellow_synthetic_2024.parquet"
    val     = sys.argv[2] if len(sys.argv) > 2 else None
    train(parquet, val_parquet=val)
