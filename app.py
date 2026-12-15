from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from pykrige.ok import OrdinaryKriging

app = Flask(__name__)

CSV_PATH = "Data_Kualitas_Udara_Manado_2026-12-07.csv"
df_raw = pd.read_csv(CSV_PATH)

PARAMETERS = [
    "PM2.5 (µg/m³)",
    "PM10 (µg/m³)",
    "HCHO (ppm)",
    "TVOC (mg/m³)",
    "CO (mg/m³)",
    "CO2 (ppm)"
]

# Faktor konversi derajat ke meter pada lintang Kota Manado (~1.48° LU)
METERS_PER_DEG_LAT = 110574.0
METERS_PER_DEG_LON = 111320.0 * np.cos(np.radians(1.485))

@app.route("/")
def index():
    return render_template("index.html", parameters=PARAMETERS)

@app.route("/api/kriging")
def run_kriging():
    param = request.args.get("param", "PM2.5 (µg/m³)")
    model = request.args.get("model", "spherical")
    grid_res = int(request.args.get("res", 75))

    if param not in PARAMETERS:
        param = "PM2.5 (µg/m³)"
    if model not in ["spherical", "exponential", "gaussian", "linear"]:
        model = "spherical"

    # Agregasi titik dengan koordinat identik
    df_clean = (
        df_raw.groupby(["Latitude", "Longitude"], as_index=False)
        .agg({
            param: "mean",
            "Desa/Kelurahan": "first",
            "Kode Titik": lambda x: ", ".join(x),
            "Intensitas": "first"
        })
    )

    lons = df_clean["Longitude"].values
    lats = df_clean["Latitude"].values
    vals = df_clean[param].values

    # Konversi koordinat ke meter lokal agar variogram dan jarak akurat
    lon0, lat0 = lons.mean(), lats.mean()
    x_m = (lons - lon0) * METERS_PER_DEG_LON
    y_m = (lats - lat0) * METERS_PER_DEG_LAT

    pad_lon = (lons.max() - lons.min()) * 0.04
    pad_lat = (lats.max() - lats.min()) * 0.04
    grid_lon = np.linspace(lons.min() - pad_lon, lons.max() + pad_lon, grid_res)
    grid_lat = np.linspace(lats.min() - pad_lat, lats.max() + pad_lat, grid_res)

    gx_m = (grid_lon - lon0) * METERS_PER_DEG_LON
    gy_m = (grid_lat - lat0) * METERS_PER_DEG_LAT

    # Hitung Ordinary Kriging dalam koordinat metrik (euclidean)
    ok = OrdinaryKriging(
        x_m,
        y_m,
        vals,
        variogram_model=model,
        nlags=12,
        weight=True,
        coordinates_type="euclidean",
        verbose=False,
        enable_plotting=False
    )

    # Gunakan 16 tetangga terdekat agar variasi lokal antar kelurahan terlihat tajam
    z_pred, ss_var = ok.execute(
        "grid",
        gx_m,
        gy_m,
        n_closest_points=16,
        backend="loop"
    )

    z_arr = np.array(z_pred)
    v_arr = np.array(ss_var)

    points = []
    for _, row in df_clean.iterrows():
        points.append({
            "lat": round(float(row["Latitude"]), 6),
            "lon": round(float(row["Longitude"]), 6),
            "kelurahan": row["Desa/Kelurahan"],
            "kode": row["Kode Titik"],
            "intensitas": row["Intensitas"],
            "value": round(float(row[param]), 4)
        })

    v_params = [round(float(p), 4) for p in ok.variogram_model_parameters]

    return jsonify({
        "parameter": param,
        "model": model,
        "variogram_params": v_params,
        "lags": [round(float(x), 1) for x in ok.lags],
        "semivariance": [round(float(y), 4) for y in ok.semivariance],
        "grid_lon": [round(float(x), 6) for x in grid_lon],
        "grid_lat": [round(float(y), 6) for y in grid_lat],
        "z_pred": np.round(z_arr, 4).tolist(),
        "variance": np.round(v_arr, 4).tolist(),
        "min_val": round(float(np.nanmin(z_arr)), 4),
        "max_val": round(float(np.nanmax(z_arr)), 4),
        "points": points
    })

if __name__ == "__main__":
    app.run(debug=True, port=5050)