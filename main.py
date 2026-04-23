"""
EnergyGuard — FastAPI Backend
Smart Energy Consumption Anomaly Detection with ML
"""

import json
import math
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from typing import List, Optional

from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

app = FastAPI(title="EnergyGuard API")

# ─── Pydantic Models ───────────────────────────────

class DataPoint(BaseModel):
    ts: str
    value: float
    isInjected: Optional[bool] = False
    injectedType: Optional[str] = None

class DetectRequest(BaseModel):
    data: List[DataPoint]
    method: str = "rolling_zscore"
    sensitivity: float = 0.05
    window: int = 24
    profile: str = "unknown"


# ─── Data Generation ──────────────────────────────

def generate_synthetic_data(profile: str, hours: int = 168) -> list:
    """Generate realistic energy data for a given household/building profile."""
    data = []
    now = datetime.now().replace(minute=0, second=0, microsecond=0)
    start_ts = now - timedelta(hours=hours)
    rng = np.random.default_rng(seed=42)

    # Profile characteristics
    profiles = {
        "industrial": dict(base=500, amp=100, wknd=0.9,  noise=20, anom_rate=0.05),
        "office":     dict(base=150, amp=200, wknd=0.3,  noise=10, anom_rate=0.03),
        "residential":dict(base=40,  amp=30,  wknd=1.05, noise=5,  anom_rate=0.02),
    }
    p = profiles.get(profile, profiles["residential"])

    num_anomalies = max(3, int(hours / 24 * p["anom_rate"] * 24))
    anomaly_indices = set(rng.choice(hours, size=min(num_anomalies, hours), replace=False))

    for i in range(hours):
        ts = start_ts + timedelta(hours=i)
        hour = ts.hour
        day = ts.weekday()

        # Daily pattern per profile
        if profile == "office":
            active = 1.0 if 8 <= hour <= 18 else 0.0
            daily = p["base"] + p["amp"] * active
        elif profile == "industrial":
            daily = p["base"] + p["amp"] * math.sin((hour - 6) * math.pi / 12)
        else:
            morning = 20 * math.exp(-0.5 * ((hour - 8) / 2) ** 2)
            evening = 40 * math.exp(-0.5 * ((hour - 19) / 3) ** 2)
            daily = p["base"] + morning + evening

        wf = p["wknd"] if day >= 5 else 1.0
        noise = rng.normal(0, p["noise"])
        value = max(0.0, daily * wf + noise)

        is_anomaly = i in anomaly_indices
        anomaly_type = None

        if is_anomaly:
            kind = rng.random()
            if kind < 0.45:
                value += (rng.random() * 0.5 + 0.5) * daily
                anomaly_type = "spike"
            elif kind < 0.75:
                value = max(0.0, value - (rng.random() * 0.5 + 0.3) * daily)
                anomaly_type = "drop"
            else:
                value += (rng.random() * 0.3 + 0.2) * daily
                anomaly_type = "drift"

        data.append({
            "ts": ts.isoformat(),
            "value": round(float(value), 2),
            "isInjected": is_anomaly,
            "injectedType": anomaly_type,
        })

    return data


# ─── ML Detection ─────────────────────────────────

def analyze_anomalies(df: pd.DataFrame, method: str, sensitivity: float):
    """Run anomaly detection on the value column. Returns (scores, is_anomaly) arrays."""
    values = df["value"].values.reshape(-1, 1)
    n = len(values)

    if n < 10:
        return np.zeros(n), np.zeros(n, dtype=bool)

    scaler = StandardScaler()
    scaled = scaler.fit_transform(values)
    contamination = max(0.01, min(0.5, float(sensitivity)))

    scores = np.zeros(n)
    flags = np.zeros(n, dtype=bool)

    if method == "iforest":
        clf = IsolationForest(contamination=contamination, random_state=42, n_estimators=200)
        clf.fit(scaled)
        raw = -clf.score_samples(scaled)
        scores = _normalise(raw)
        flags = clf.predict(scaled) == -1

    elif method == "lof":
        k = min(20, max(2, n // 2))
        clf = LocalOutlierFactor(n_neighbors=k, contamination=contamination)
        flags = clf.fit_predict(scaled) == -1
        raw = -clf.negative_outlier_factor_
        scores = _normalise(raw)

    elif method == "autoencoder":
        win = min(24, n // 4)
        if win < 3:
            return _rolling_zscore(values, contamination)
        windows = np.array([scaled[i:i + win, 0] for i in range(n - win + 1)])
        pca = PCA(n_components=max(1, win // 2))
        pca.fit(windows)
        recon = pca.inverse_transform(pca.transform(windows))
        errors = np.mean((windows - recon) ** 2, axis=1)
        padded = np.zeros(n)
        padded[win - 1:] = errors
        padded[:win - 1] = errors[0]
        scores = _normalise(padded)
        thresh = np.percentile(scores, 100 * (1 - contamination))
        flags = scores > thresh

    elif method == "ensemble":
        # Isolation Forest
        clf_if = IsolationForest(contamination=contamination, random_state=42, n_estimators=200)
        clf_if.fit(scaled)
        s_if = _normalise(-clf_if.score_samples(scaled))

        # LOF
        k = min(20, max(2, n // 2))
        clf_lof = LocalOutlierFactor(n_neighbors=k, contamination=contamination)
        clf_lof.fit_predict(scaled)
        s_lof = _normalise(-clf_lof.negative_outlier_factor_)

        scores = (s_if + s_lof) / 2
        thresh = np.percentile(scores, 100 * (1 - contamination))
        flags = scores > thresh

    else:  # rolling_zscore (default)
        scores, flags = _rolling_zscore(values, contamination)

    return scores, flags


def _normalise(arr):
    mn, mx = arr.min(), arr.max()
    return (arr - mn) / (mx - mn + 1e-10)


def _rolling_zscore(values, contamination):
    series = pd.Series(values[:, 0])
    rm = series.rolling(window=24, min_periods=1).mean()
    rs = series.rolling(window=24, min_periods=1).std().fillna(series.std())
    z = np.abs((series - rm) / (rs + 1e-10))
    scores = _normalise(z.values)
    z_thresh = float(np.interp(contamination, [0.01, 0.25], [3.5, 1.5]))
    flags = z.values > z_thresh
    return scores, flags


# ─── Actionable Insights ─────────────────────────

def get_probable_cause(value, mean, std, hour, profile, atype):
    if profile == "office":
        if (0 <= hour <= 5 or 20 <= hour <= 23) and value > mean:
            return "Off-hours equipment running (HVAC / lights left on)"
        if atype == "drop" and 9 <= hour <= 17:
            return "Unexpected power loss or server cluster shutdown"
    elif profile == "industrial":
        if atype == "spike":
            return "Heavy machinery simultaneous startup / motor fault"
        if atype == "drop":
            return "Production line halt or planned maintenance"
    else:  # residential / unknown
        if atype == "spike" and 1 <= hour <= 5:
            return "Unusual night activity (EV charger or faulty appliance)"
        if atype == "drop" and 18 <= hour <= 21:
            return "Expected evening peak missing (sensor fault or outage)"

    # Generic fallbacks
    if atype == "spike":
        return "Sudden load surge (possible faulty appliance)"
    elif atype == "drop":
        return "Unexpected consumption drop (sensor error or shutdown)"
    return "Sustained abnormal baseline shift"


# ─── Helper: convert NaN/Inf to None for JSON ────

def _safe(v):
    if isinstance(v, (float, np.floating)):
        if math.isnan(v) or math.isinf(v):
            return 0.0
    return v


# ═══════════════════════════════════════════════════
#   API ENDPOINTS
# ═══════════════════════════════════════════════════

@app.get("/api/generate")
async def api_generate(profile: str = "residential", windowHours: int = 168):
    data = generate_synthetic_data(profile, windowHours)
    return {"status": "ok", "data": data}


@app.post("/api/detect")
async def api_detect(req: DetectRequest):
    if not req.data:
        raise HTTPException(400, "No data provided")

    df = pd.DataFrame([d.model_dump() for d in req.data])
    scores, flags = analyze_anomalies(df, req.method, req.sensitivity)

    mean = float(df["value"].mean())
    std  = float(df["value"].std())
    q1   = float(df["value"].quantile(0.25))
    q3   = float(df["value"].quantile(0.75))

    stats = {
        "mean":   _safe(mean),
        "std":    _safe(std),
        "median": _safe(float(df["value"].median())),
        "q1":     _safe(q1),
        "q3":     _safe(q3),
        "iqr":    _safe(q3 - q1),
        "min":    _safe(float(df["value"].min())),
        "max":    _safe(float(df["value"].max())),
    }

    anomalies = []
    results = []

    for i, row in df.iterrows():
        d = row.to_dict()
        d["_flagged"] = bool(flags[i])
        d["zScore"] = float(_safe(scores[i]))

        if d["_flagged"]:
            val = d["value"]
            try:
                ts_dt = datetime.fromisoformat(str(d["ts"]).replace("Z", "+00:00"))
            except Exception:
                ts_dt = datetime.now()

            dev = val - mean
            if dev > std * 1.5:
                a_type = "spike"
            elif dev < -std * 1.5:
                a_type = "drop"
            else:
                a_type = "drift"

            if scores[i] > 0.8:
                severity = "critical"
            elif scores[i] > 0.6:
                severity = "high"
            else:
                severity = "medium"

            cause = get_probable_cause(val, mean, std, ts_dt.hour, req.profile, a_type)

            d.update({"type": a_type, "severity": severity, "cause": cause, "index": int(i)})
            anomalies.append(d)

        results.append(d)

    return {"status": "ok", "data": results, "anomalies": anomalies, "stats": stats}


@app.post("/api/upload")
async def api_upload(
    file: UploadFile = File(...),
    method: str = Form("rolling_zscore"),
    sensitivity: float = Form(0.05),
    window: int = Form(24),
):
    content = await file.read()
    fname = (file.filename or "").lower()
    data: list = []

    try:
        if fname.endswith(".csv") or fname.endswith(".txt"):
            lines = content.decode("utf-8").splitlines()
            start = 1 if lines and ("ts" in lines[0].lower() or "time" in lines[0].lower()) else 0
            for line in lines[start:]:
                parts = line.split(",")
                if len(parts) >= 2:
                    try:
                        data.append({"ts": parts[0].strip(), "value": float(parts[1].strip())})
                    except ValueError:
                        continue
        elif fname.endswith(".json"):
            raw = json.loads(content)
            for item in raw:
                ts = item.get("ts") or item.get("timestamp") or item.get("time")
                val = item.get("value") or item.get("val")
                if ts is not None and val is not None:
                    data.append({"ts": str(ts), "value": float(val)})
        else:
            raise HTTPException(400, "Unsupported file format — use .csv, .txt, or .json")

        if not data:
            raise HTTPException(400, "No valid data points found")

        req = DetectRequest(data=data, method=method, sensitivity=sensitivity, window=window)
        return await api_detect(req)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, str(e))


# ─── Static Files (MUST come AFTER all API routes) ─

app.mount("/", StaticFiles(directory=str(Path(__file__).parent), html=True), name="static")


# ─── Entry Point ──────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
