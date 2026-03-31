"""
Feature Engineering Pipeline — NYC TLC Trip Duration
=====================================================
All transformations are:
  1. Stateless (no leakage from train into test)
  2. Vectorized (no Python loops over rows)
  3. Schema-validated at the entry point
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Optional


# ── Zone metadata ─────────────────────────────────────────────────────────────

# Centroid coordinates for all 263 TLC taxi zones.
# When running on real data, you can join with the actual taxi_zone_lookup.csv
# and the shapefile centroids.  Here we embed the same dictionary as the
# generator so features are consistent.
from data_generator import ZONE_COORDS, BOROUGH_MAP, BOROUGH_NAMES

# Precompute arrays for fast vectorized lookup
_MAX_ZONE = max(ZONE_COORDS.keys()) + 1
_LAT_LUT  = np.zeros(_MAX_ZONE)
_LON_LUT  = np.zeros(_MAX_ZONE)
_BOR_LUT  = np.zeros(_MAX_ZONE, dtype=np.int8)

for zid, (lat, lon) in ZONE_COORDS.items():
    _LAT_LUT[zid] = lat
    _LON_LUT[zid] = lon

for zid, bor in BOROUGH_MAP.items():
    _BOR_LUT[zid] = bor


# ── Haversine distance ─────────────────────────────────────────────────────────

def haversine_km(lat1: np.ndarray, lon1: np.ndarray,
                 lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Vectorized haversine distance in kilometres."""
    R = 6_371.0
    φ1, φ2 = np.radians(lat1), np.radians(lat2)
    Δφ = np.radians(lat2 - lat1)
    Δλ = np.radians(lon2 - lon1)
    a = np.sin(Δφ / 2) ** 2 + np.cos(φ1) * np.cos(φ2) * np.sin(Δλ / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def zone_haversine(pu: np.ndarray, do: np.ndarray) -> np.ndarray:
    """Haversine distance (km) between zone centroids — fully vectorised."""
    pu = np.asarray(pu, dtype=int)
    do = np.asarray(do, dtype=int)
    # Clip unknown zones to 0 (coords = 0,0 → distance will be ~0)
    pu = np.clip(pu, 0, _MAX_ZONE - 1)
    do = np.clip(do, 0, _MAX_ZONE - 1)
    return haversine_km(_LAT_LUT[pu], _LON_LUT[pu],
                        _LAT_LUT[do], _LON_LUT[do])


# ── Rush-hour & temporal flags ─────────────────────────────────────────────────

def rush_hour_flag(hour: np.ndarray) -> np.ndarray:
    """1 if AM or PM rush, 0 otherwise."""
    h = np.asarray(hour, dtype=int)
    return (((h >= 7) & (h <= 9)) | ((h >= 16) & (h <= 19))).astype(np.int8)


def time_of_day_bin(hour: np.ndarray) -> np.ndarray:
    """
    0 = night (22–5), 1 = morning (6–9), 2 = midday (10–15),
    3 = evening (16–21).
    """
    h = np.asarray(hour, dtype=int)
    bins = np.zeros(len(h), dtype=np.int8)
    bins[(h >= 6) & (h <= 9)]  = 1
    bins[(h >= 10) & (h <= 15)] = 2
    bins[(h >= 16) & (h <= 21)] = 3
    return bins


def is_weekend(dayofweek: np.ndarray) -> np.ndarray:
    """1 for Saturday/Sunday (Mon=0…Sun=6)."""
    return (np.asarray(dayofweek, dtype=int) >= 5).astype(np.int8)


# ── Bearing between zone centroids ────────────────────────────────────────────

def bearing_deg(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Compass bearing from pickup to dropoff (0–360)."""
    φ1 = np.radians(lat1);  φ2 = np.radians(lat2)
    Δλ = np.radians(lon2 - lon1)
    x  = np.sin(Δλ) * np.cos(φ2)
    y  = np.cos(φ1) * np.sin(φ2) - np.sin(φ1) * np.cos(φ2) * np.cos(Δλ)
    return (np.degrees(np.arctan2(x, y)) + 360) % 360


def zone_bearing(pu: np.ndarray, do: np.ndarray) -> np.ndarray:
    pu = np.clip(np.asarray(pu, dtype=int), 0, _MAX_ZONE - 1)
    do = np.clip(np.asarray(do, dtype=int), 0, _MAX_ZONE - 1)
    return bearing_deg(_LAT_LUT[pu], _LON_LUT[pu],
                       _LAT_LUT[do], _LON_LUT[do])


# ── Borough encoding ──────────────────────────────────────────────────────────

def lookup_borough(zones: np.ndarray) -> np.ndarray:
    """Map zone IDs → borough codes (1-5)."""
    zones = np.clip(np.asarray(zones, dtype=int), 0, _MAX_ZONE - 1)
    return _BOR_LUT[zones]


def same_borough_flag(pu: np.ndarray, do: np.ndarray) -> np.ndarray:
    """1 if pickup and dropoff are in the same borough."""
    pu_bor = lookup_borough(np.asarray(pu, dtype=int))
    do_bor = lookup_borough(np.asarray(do, dtype=int))
    return (pu_bor == do_bor).astype(np.int8)


def airport_trip_flag(pu: np.ndarray, do: np.ndarray) -> np.ndarray:
    """1 if either end is JFK (132) or LGA (138)."""
    pu = np.asarray(pu, dtype=int)
    do = np.asarray(do, dtype=int)
    return (np.isin(pu, [132, 138]) | np.isin(do, [132, 138])).astype(np.int8)


# ── Main feature builder ───────────────────────────────────────────────────────

REQUIRED_COLS = {
    "tpep_pickup_datetime", "PULocationID", "DOLocationID",
}

OPTIONAL_COLS = {
    "passenger_count", "RatecodeID", "VendorID",
    "trip_distance",           # used as a sanity feature; not always available at inference
    "congestion_surcharge",
}


def build_features(df: pd.DataFrame,
                   include_distance: bool = True) -> pd.DataFrame:
    """
    Transform a raw TLC chunk into a model-ready feature matrix.

    Parameters
    ----------
    df               : Raw dataframe with TLC schema columns.
    include_distance : Include trip_distance if present.
                       At inference time (no GPS odometer), set False.

    Returns
    -------
    pd.DataFrame of engineered features — NO target column included.
    """
    missing = REQUIRED_COLS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    feats = pd.DataFrame(index=df.index)

    # ── Temporal features ──────────────────────────────────────────────────────
    pickup = pd.to_datetime(df["tpep_pickup_datetime"])
    hour        = pickup.dt.hour.to_numpy()
    dow         = pickup.dt.dayofweek.to_numpy()
    month       = pickup.dt.month.to_numpy()

    feats["pickup_hour"]        = hour
    feats["pickup_dow"]         = dow
    feats["pickup_month"]       = month
    feats["is_weekend"]         = is_weekend(dow)
    feats["rush_hour"]          = rush_hour_flag(hour)
    feats["time_of_day_bin"]    = time_of_day_bin(hour)
    # Cyclical encoding avoids discontinuity at midnight / end of week
    feats["hour_sin"]           = np.sin(2 * np.pi * hour / 24)
    feats["hour_cos"]           = np.cos(2 * np.pi * hour / 24)
    feats["dow_sin"]            = np.sin(2 * np.pi * dow / 7)
    feats["dow_cos"]            = np.cos(2 * np.pi * dow / 7)
    feats["month_sin"]          = np.sin(2 * np.pi * month / 12)
    feats["month_cos"]          = np.cos(2 * np.pi * month / 12)

    # ── Location features ──────────────────────────────────────────────────────
    pu = df["PULocationID"].to_numpy()
    do = df["DOLocationID"].to_numpy()

    feats["PULocationID"]       = pu
    feats["DOLocationID"]       = do
    feats["pu_borough"]         = lookup_borough(pu)
    feats["do_borough"]         = lookup_borough(do)
    feats["same_borough"]       = same_borough_flag(pu, do)
    feats["airport_trip"]       = airport_trip_flag(pu, do)

    # ── Route features ─────────────────────────────────────────────────────────
    dist_km                     = zone_haversine(pu, do)
    feats["haversine_km"]       = dist_km
    feats["haversine_km_sq"]    = dist_km ** 2        # non-linearity hint
    feats["log_haversine_km"]   = np.log1p(dist_km)
    feats["bearing_deg"]        = zone_bearing(pu, do)
    feats["bearing_sin"]        = np.sin(np.radians(feats["bearing_deg"]))
    feats["bearing_cos"]        = np.cos(np.radians(feats["bearing_deg"]))

    # Pickup/dropoff absolute coordinates (zone centroids)
    feats["pu_lat"]             = _LAT_LUT[np.clip(pu, 0, _MAX_ZONE-1)]
    feats["pu_lon"]             = _LON_LUT[np.clip(pu, 0, _MAX_ZONE-1)]
    feats["do_lat"]             = _LAT_LUT[np.clip(do, 0, _MAX_ZONE-1)]
    feats["do_lon"]             = _LON_LUT[np.clip(do, 0, _MAX_ZONE-1)]

    # Delta lat/lon (direction heuristic)
    feats["delta_lat"]          = feats["do_lat"] - feats["pu_lat"]
    feats["delta_lon"]          = feats["do_lon"] - feats["pu_lon"]

    # ── Trip attributes ────────────────────────────────────────────────────────
    if "passenger_count" in df.columns:
        feats["passenger_count"] = df["passenger_count"].fillna(1).clip(1, 6)
    if "RatecodeID" in df.columns:
        feats["ratecode"]        = df["RatecodeID"].fillna(1).astype(int)
    if "VendorID" in df.columns:
        feats["vendor"]          = df["VendorID"].fillna(1).astype(int)
    if "congestion_surcharge" in df.columns:
        feats["congestion"]      = (df["congestion_surcharge"] > 0).astype(np.int8)

    if include_distance and "trip_distance" in df.columns:
        td = df["trip_distance"].fillna(0).clip(0, 100)
        feats["trip_distance"]   = td
        feats["log_trip_dist"]   = np.log1p(td)

    return feats


def build_target(df: pd.DataFrame,
                 min_sec: int = 60,
                 max_sec: int = 10_800) -> pd.Series:
    """
    Compute trip_duration_seconds from raw timestamps.
    Returns log1p-transformed target for regression stability.
    Also returns a validity mask for filtering outliers.
    """
    if "trip_duration_seconds" in df.columns:
        dur = df["trip_duration_seconds"].to_numpy(dtype=float)
    else:
        dur = (
            pd.to_datetime(df["tpep_dropoff_datetime"]) -
            pd.to_datetime(df["tpep_pickup_datetime"])
        ).dt.total_seconds().to_numpy()

    valid = (dur >= min_sec) & (dur <= max_sec)
    log_dur = np.log1p(dur)
    return pd.Series(log_dur, index=df.index, name="log_duration"), \
           pd.Series(valid,   index=df.index, name="valid_mask")


def get_feature_names() -> list[str]:
    """Return the canonical ordered feature list (for column alignment)."""
    return [
        "pickup_hour", "pickup_dow", "pickup_month",
        "is_weekend", "rush_hour", "time_of_day_bin",
        "hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos",
        "PULocationID", "DOLocationID", "pu_borough", "do_borough",
        "same_borough", "airport_trip",
        "haversine_km", "haversine_km_sq", "log_haversine_km",
        "bearing_deg", "bearing_sin", "bearing_cos",
        "pu_lat", "pu_lon", "do_lat", "do_lon",
        "delta_lat", "delta_lon",
        "passenger_count", "ratecode", "vendor", "congestion",
        "trip_distance", "log_trip_dist",
    ]
