"""
NYC TLC Synthetic Data Generator
=================================
Mirrors the exact schema of yellow_tripdata_*.parquet files.
Swap generate_parquet_chunks() with a real pyarrow.parquet.ParquetFile
iterator when running on the actual dataset — the rest of the pipeline
is identical.
"""

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pathlib import Path

# ── Real NYC taxi-zone centroid coordinates (zone_id → lat, lon) ──────────────
# Subset of the 263 official TLC zones; enough to build realistic haversine features.
ZONE_COORDS = {
    1:  (40.6892, -74.0445),  # EWR
    4:  (40.7282, -73.7949),  # Alphabet City
    12: (40.8605, -73.8972),  # Bay Chester
    13: (40.6501, -73.9496),  # Bay Ridge
    24: (40.6346, -74.1143),  # Bloomfield/Emerson Hill
    25: (40.6302, -74.1193),  # Boerum Hill
    33: (40.7043, -73.9867),  # Brooklyn Heights
    36: (40.6943, -73.9862),  # Bushwick North
    37: (40.6832, -73.9243),  # Bushwick South
    40: (40.7617, -73.9750),  # Central Park
    41: (40.7128, -74.0134),  # Chelsea
    42: (40.7527, -73.9772),  # Chrysler/Tudor City
    43: (40.7549, -73.9840),  # Citigroup Center
    45: (40.6788, -73.9442),  # Crown Heights North
    48: (40.6584, -73.9455),  # Crown Heights South
    50: (40.6472, -73.9536),  # Ditmas Park/Flatbush
    68: (40.7484, -73.9967),  # Hudson Yards/Chelsea W
    74: (40.7614, -73.9776),  # East Harlem North
    75: (40.7943, -73.9417),  # East Harlem South
    79: (40.7282, -73.9846),  # East Village
    87: (40.6890, -73.9802),  # Flatbush/Ditmas Park
    88: (40.6413, -73.9736),  # Flatlands
    90: (40.7648, -73.8634),  # Flushing
    100:(40.7580, -73.8269),  # Forest Hills
    107:(40.7290, -73.7989),  # Fresh Meadows
    113:(40.7031, -74.0170),  # Garment District
    114:(40.8303, -73.9256),  # Highbridge Park
    116:(40.7488, -73.9878),  # Hell's Kitchen N
    120:(40.7540, -73.9846),  # Hudson Sq
    125:(40.7965, -73.9350),  # Inwood Hill Park
    127:(40.6920, -73.9868),  # Jamaica Bay
    132:(40.6413, -73.7818),  # JFK Airport
    138:(40.7741, -73.8727),  # LaGuardia Airport
    140:(40.7614, -73.9842),  # Lincoln Square East
    141:(40.7622, -73.9873),  # Lincoln Square West
    142:(40.7171, -74.0143),  # Little Italy/NoLiTa
    143:(40.7190, -73.9990),  # Lower East Side
    144:(40.6890, -73.9349),  # Madison
    148:(40.7580, -73.9855),  # Manhattan Valley
    151:(40.7794, -73.9632),  # Manhattanville
    152:(40.8057, -73.9480),  # Marble Hill
    153:(40.7488, -73.9970),  # Meatpacking/West Village W
    158:(40.7061, -74.0088),  # Midtown Center
    161:(40.7549, -73.9840),  # Midtown East
    162:(40.7571, -73.9927),  # Midtown North
    163:(40.7510, -73.9935),  # Midtown South
    164:(40.7421, -74.0045),  # Morningside Heights
    166:(40.7942, -73.9590),  # Mount Hope
    170:(40.6870, -73.9751),  # Murray Hill
    186:(40.7280, -73.9944),  # Penn Station/Madison Sq W
    194:(40.7508, -73.9971),  # Queensbridge/Ravenswood
    202:(40.7228, -73.9880),  # Ridgewood
    209:(40.6617, -73.9593),  # Sheepshead Bay
    211:(40.7143, -74.0061),  # SoHo
    224:(40.7063, -73.9977),  # Tribeca/Civic Center
    229:(40.7282, -73.9937),  # Union Sq
    230:(40.7245, -73.9946),  # Upper East Side N
    231:(40.7735, -73.9566),  # Upper East Side S
    232:(40.7843, -73.9784),  # Upper West Side N
    233:(40.7794, -73.9816),  # Upper West Side S
    234:(40.8235, -73.9490),  # Van Cortlandt Park
    236:(40.7290, -73.9889),  # Washington Heights North
    237:(40.8442, -73.9390),  # Washington Heights South
    238:(40.8585, -73.9290),  # West Brighton
    239:(40.7500, -73.9957),  # West Chelsea/Hudson Yards
    243:(40.7548, -73.9855),  # West Midtown
    244:(40.7571, -74.0045),  # West Village
    246:(40.7087, -74.0181),  # World Trade Center
    249:(40.7063, -74.0080),  # Yorkville East
    261:(40.7740, -73.8724),  # LaGuardia Airport Area
    262:(40.6413, -73.7818),  # JFK Area
    263:(40.6890, -74.1770),  # Newark Airport
}

ZONE_IDS = list(ZONE_COORDS.keys())

BOROUGH_MAP = {
    # Manhattan zones
    4:1, 12:2, 24:3, 25:4, 33:1, 36:4, 37:4, 40:1, 41:1, 42:1, 43:1, 45:4,
    48:4, 50:4, 68:1, 74:1, 75:1, 79:1, 87:4, 88:4, 90:3, 100:3, 107:3,
    113:1, 114:2, 116:1, 120:1, 125:1, 127:4, 132:3, 138:3, 140:1, 141:1,
    142:1, 143:1, 144:4, 148:1, 151:1, 152:1, 153:1, 158:1, 161:1, 162:1,
    163:1, 164:1, 166:2, 170:1, 186:1, 194:3, 202:3, 209:4, 211:1, 224:1,
    229:1, 230:1, 231:1, 232:1, 233:1, 234:2, 236:1, 237:1, 238:2, 239:1,
    243:1, 244:1, 246:1, 249:1, 261:3, 262:3, 263:5, 1:5,
}
# 1=Manhattan, 2=Bronx, 3=Queens, 4=Brooklyn, 5=Staten Island/EWR

BOROUGH_NAMES = {1:"Manhattan", 2:"Bronx", 3:"Queens", 4:"Brooklyn", 5:"Other"}


def _sample_zones(n: int, rng: np.random.Generator):
    """Sample pickup/dropoff zone IDs with Manhattan-heavy distribution."""
    manhattan_zones = [z for z, b in BOROUGH_MAP.items() if b == 1]
    other_zones = [z for z in ZONE_IDS if z not in manhattan_zones]

    pu_pool = (manhattan_zones * 4) + other_zones   # 80% Manhattan pickups
    do_pool = (manhattan_zones * 3) + other_zones   # 75% Manhattan dropoffs

    pu = rng.choice(pu_pool, size=n)
    do = rng.choice(do_pool, size=n)
    return pu, do


def generate_chunk(n_rows: int = 50_000, seed: int = 42) -> pd.DataFrame:
    """
    Generate one chunk of synthetic TLC yellow-taxi trip records.
    Schema matches the official data dictionary exactly.
    """
    rng = np.random.default_rng(seed)

    # ── Timestamps ────────────────────────────────────────────────────────────
    # Bias toward rush hours: 7-9 AM, 4-7 PM
    hour_weights = np.array([
        0.5, 0.3, 0.2, 0.2, 0.3, 0.6,   # 0-5
        1.0, 2.5, 2.8, 1.8, 1.2, 1.3,   # 6-11
        1.5, 1.6, 1.4, 1.5, 2.0, 2.9,   # 12-17
        2.7, 2.2, 1.8, 1.4, 1.0, 0.7,   # 18-23
    ])
    hour_weights /= hour_weights.sum()

    pickup_hour   = rng.choice(24, size=n_rows, p=hour_weights)
    pickup_minute = rng.integers(0, 60, size=n_rows)
    pickup_second = rng.integers(0, 60, size=n_rows)
    pickup_day    = rng.integers(1, 29, size=n_rows)
    pickup_month  = rng.integers(1, 13, size=n_rows)
    pickup_year   = rng.choice([2022, 2023, 2024], size=n_rows, p=[0.2, 0.4, 0.4])

    pickup_ts = pd.to_datetime({
        "year": pickup_year, "month": pickup_month, "day": pickup_day,
        "hour": pickup_hour, "minute": pickup_minute, "second": pickup_second,
    })

    # Trip duration: lognormal, conditioned on hour (rush = longer)
    rush = ((pickup_hour >= 7) & (pickup_hour <= 9)) | \
           ((pickup_hour >= 16) & (pickup_hour <= 19))
    base_duration = np.where(rush,
        rng.lognormal(mean=6.5, sigma=0.7, size=n_rows),   # ~10-30 min rush
        rng.lognormal(mean=6.0, sigma=0.8, size=n_rows),   # ~5-20 min off-peak
    )
    trip_duration_sec = np.clip(base_duration, 60, 10800).astype(int)
    dropoff_ts = pickup_ts + pd.to_timedelta(trip_duration_sec, unit="s")

    # ── Locations ─────────────────────────────────────────────────────────────
    pu_zones, do_zones = _sample_zones(n_rows, rng)

    # ── Distance (correlated with duration + zone pair) ───────────────────────
    def haversine_vec(z1, z2):
        R = 6371.0
        lat1 = np.radians(np.array([ZONE_COORDS[z][0] for z in z1]))
        lon1 = np.radians(np.array([ZONE_COORDS[z][1] for z in z1]))
        lat2 = np.radians(np.array([ZONE_COORDS[z][0] for z in z2]))
        lon2 = np.radians(np.array([ZONE_COORDS[z][1] for z in z2]))
        dlat, dlon = lat2 - lat1, lon2 - lon1
        a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
        return 2 * R * np.arcsin(np.sqrt(a))

    straight_km = haversine_vec(pu_zones, do_zones)
    # Add noise: actual road distance ≈ 1.2–1.5× straight-line
    road_factor = rng.uniform(1.2, 1.5, size=n_rows)
    trip_distance = straight_km * road_factor * 0.621371  # convert to miles

    # ── Fares ─────────────────────────────────────────────────────────────────
    base_fare = 2.50 + 0.50 * trip_distance + rng.normal(0, 0.5, size=n_rows)
    tip_amount = np.where(rng.random(n_rows) < 0.7,
                          base_fare * rng.uniform(0.15, 0.30, n_rows), 0.0)

    df = pd.DataFrame({
        "VendorID":               rng.choice([1, 2], size=n_rows),
        "tpep_pickup_datetime":   pickup_ts,
        "tpep_dropoff_datetime":  dropoff_ts,
        "passenger_count":        rng.choice([1,1,1,2,2,3,4,5,6],size=n_rows),
        "trip_distance":          np.round(trip_distance, 2),
        "RatecodeID":             rng.choice([1,1,1,1,2,3,4,5,6], size=n_rows),
        "store_and_fwd_flag":     rng.choice(["N","N","N","Y"], size=n_rows),
        "PULocationID":           pu_zones,
        "DOLocationID":           do_zones,
        "payment_type":           rng.choice([1,1,2,3,4], size=n_rows),
        "fare_amount":            np.round(np.clip(base_fare, 2.5, 200), 2),
        "extra":                  rng.choice([0, 0.5, 1.0], size=n_rows),
        "mta_tax":                0.50,
        "tip_amount":             np.round(np.clip(tip_amount, 0, 50), 2),
        "tolls_amount":           np.where(rng.random(n_rows) < 0.08,
                                    rng.choice([6.12, 9.54, 12.24], n_rows), 0.0),
        "improvement_surcharge":  0.30,
        "total_amount":           None,   # derived below
        "congestion_surcharge":   rng.choice([0, 2.50], size=n_rows, p=[0.1, 0.9]),
        "airport_fee":            np.where(
                                    (pu_zones == 132) | (pu_zones == 138) |
                                    (do_zones == 132) | (do_zones == 138),
                                    1.25, 0.0),
    })

    df["total_amount"] = (df["fare_amount"] + df["extra"] + df["mta_tax"] +
                          df["tip_amount"] + df["tolls_amount"] +
                          df["improvement_surcharge"] + df["congestion_surcharge"] +
                          df["airport_fee"]).round(2)

    # Target variable
    df["trip_duration_seconds"] = trip_duration_sec

    return df


def write_synthetic_parquet(path: str, n_chunks: int = 4, rows_per_chunk: int = 50_000):
    """Write multi-chunk parquet that mimics the real TLC files."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    total = 0
    for i in range(n_chunks):
        chunk = generate_chunk(n_rows=rows_per_chunk, seed=i * 137)
        table = pa.Table.from_pandas(chunk)
        if writer is None:
            writer = pq.ParquetWriter(path, table.schema)
        writer.write_table(table)
        total += len(chunk)
        print(f"  Written chunk {i+1}/{n_chunks} | rows so far: {total:,}")
    if writer:
        writer.close()
    print(f"✓ Parquet written → {path}  ({total:,} rows total)")


if __name__ == "__main__":
    write_synthetic_parquet("data/yellow_synthetic_2024.parquet",
                            n_chunks=6, rows_per_chunk=50_000)
