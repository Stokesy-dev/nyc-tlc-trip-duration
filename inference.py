"""
Inference & Analysis — NYC TLC Trip Duration Model
===================================================
Load the trained LightGBM model and run predictions on new inputs.
Also includes SHAP-style feature importance breakdown and an
end-to-end batch inference example.
"""

from __future__ import annotations
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb

sys.path.insert(0, str(Path(__file__).parent))
from feature_engineering import build_features


# ── Model loader ──────────────────────────────────────────────────────────────

class TripDurationPredictor:
    """
    Lightweight inference wrapper.
    Loads the serialized model + metadata once, then predicts in seconds.
    """

    def __init__(self, model_dir: str = "models"):
        model_dir = Path(model_dir)
        self.booster = lgb.Booster(
            model_file=str(model_dir / "lgbm_trip_duration.txt")
        )
        with open(model_dir / "model_meta.json") as f:
            self.meta = json.load(f)
        self.feature_cols = self.meta["feature_cols"]

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """
        Predict trip duration in seconds for each row in df.

        Required columns:
            tpep_pickup_datetime, PULocationID, DOLocationID

        Optional (will be imputed if missing):
            passenger_count, trip_distance, RatecodeID, VendorID,
            congestion_surcharge
        """
        feats = build_features(df)
        for col in self.feature_cols:
            if col not in feats.columns:
                feats[col] = 0
        feats = feats[self.feature_cols]
        log_pred = self.booster.predict(feats)
        return np.expm1(log_pred)

    def predict_minutes(self, df: pd.DataFrame) -> np.ndarray:
        return self.predict(df) / 60.0

    def feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        imp = pd.DataFrame({
            "feature":    self.feature_cols,
            "importance": self.booster.feature_importance(importance_type="gain"),
        }).sort_values("importance", ascending=False).head(top_n)
        imp["pct"] = 100 * imp["importance"] / imp["importance"].sum()
        return imp.reset_index(drop=True)


# ── Demo: single trip predictions ────────────────────────────────────────────

def demo_predictions(predictor: TripDurationPredictor):
    """Run representative NYC trip scenarios through the model."""
    scenarios = [
        {
            "desc":                  "Midtown → JFK (AM rush, weekday)",
            "tpep_pickup_datetime":  "2024-01-15 08:30:00",
            "PULocationID":          161,   # Midtown East
            "DOLocationID":          132,   # JFK Airport
            "passenger_count":       1,
            "trip_distance":         15.2,
            "RatecodeID":            2,     # JFK flat rate
            "congestion_surcharge":  2.5,
        },
        {
            "desc":                  "Upper East Side → Lower East Side (midday)",
            "tpep_pickup_datetime":  "2024-01-15 13:00:00",
            "PULocationID":          231,
            "DOLocationID":          143,
            "passenger_count":       2,
            "trip_distance":         3.8,
            "congestion_surcharge":  2.5,
        },
        {
            "desc":                  "Brooklyn → Manhattan (PM rush)",
            "tpep_pickup_datetime":  "2024-01-15 17:30:00",
            "PULocationID":          33,    # Brooklyn Heights
            "DOLocationID":          186,   # Penn Station area
            "passenger_count":       1,
            "trip_distance":         5.1,
            "congestion_surcharge":  2.5,
        },
        {
            "desc":                  "Night ride — SoHo → West Village",
            "tpep_pickup_datetime":  "2024-01-16 02:15:00",
            "PULocationID":          211,
            "DOLocationID":          244,
            "passenger_count":       3,
            "trip_distance":         1.2,
            "congestion_surcharge":  0.0,
        },
        {
            "desc":                  "Queens → Bronx (weekend morning)",
            "tpep_pickup_datetime":  "2024-01-20 10:00:00",
            "PULocationID":          90,    # Flushing
            "DOLocationID":          166,   # Mount Hope (Bronx)
            "passenger_count":       2,
            "trip_distance":         12.7,
            "congestion_surcharge":  0.0,
        },
        {
            "desc":                  "LGA → Midtown South (early morning)",
            "tpep_pickup_datetime":  "2024-01-15 06:00:00",
            "PULocationID":          138,   # LaGuardia Airport
            "DOLocationID":          163,   # Midtown South
            "passenger_count":       1,
            "trip_distance":         9.4,
            "RatecodeID":            1,
            "congestion_surcharge":  2.5,
        },
    ]

    df = pd.DataFrame(scenarios)
    preds_sec = predictor.predict(df)
    preds_min = preds_sec / 60.0

    print("\n" + "=" * 70)
    print("  NYC TLC Trip Duration — Inference Demo")
    print("=" * 70)
    for i, row in df.iterrows():
        print(f"\n  📍 {row['desc']}")
        print(f"     Predicted: {preds_sec[i]:.0f}s  ({preds_min[i]:.1f} min)")

    return df, preds_sec


# ── Batch inference over a parquet file ───────────────────────────────────────

def batch_infer_parquet(predictor: TripDurationPredictor,
                        parquet_path: str,
                        output_csv: str = "predictions.csv",
                        chunk_size: int = 50_000):
    """
    Stream a parquet file, predict per chunk, write predictions to CSV.
    Memory-safe for arbitrarily large files.
    """
    import pyarrow.parquet as pq

    pf    = pq.ParquetFile(parquet_path)
    first = True
    total = 0

    with open(output_csv, "w") as out_f:
        for rg in range(pf.num_row_groups):
            chunk  = pf.read_row_group(rg).to_pandas()
            preds  = predictor.predict(chunk)
            result = pd.DataFrame({
                "pickup":          chunk["tpep_pickup_datetime"],
                "PU_zone":         chunk["PULocationID"],
                "DO_zone":         chunk["DOLocationID"],
                "pred_seconds":    preds.round(0).astype(int),
                "pred_minutes":    (preds / 60).round(2),
            })
            result.to_csv(out_f, index=False, header=first)
            first  = False
            total += len(result)

    print(f"✓ Wrote {total:,} predictions → {output_csv}")


if __name__ == "__main__":
    predictor = TripDurationPredictor("models")
    demo_predictions(predictor)

    print("\n── Feature Importance ───────────────────────────────────────")
    imp = predictor.feature_importance(top_n=15)
    for _, row in imp.iterrows():
        bar = "█" * int(row["pct"] / imp["pct"].max() * 30)
        print(f"  {row['feature']:<25} {bar}  {row['pct']:.1f}%")
