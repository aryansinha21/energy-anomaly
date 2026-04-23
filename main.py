"""
EnergyGuard v2 — FastAPI Backend
Smart Energy Consumption Anomaly Detection with Multi-Feature ML,
Pattern Analysis, Cost Estimation, and Actionable Recommendations.
"""

import json, math
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
from collections import defaultdict

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from typing import List, Optional

from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

app = FastAPI(title="EnergyGuard v2 API")

# ═══════════════════════════════════════════════════
#   PYDANTIC MODELS
# ═══════════════════════════════════════════════════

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

class CostRequest(BaseModel):
    data: List[DataPoint]
    rate: float = 8.0          # ₹ per kWh
    anomalyIndices: List[int] = []

class PatternRequest(BaseModel):
    data: List[DataPoint]

class RecommendationRequest(BaseModel):
    data: List[DataPoint]
    anomalies: list = []
    stats: dict = {}
    profile: str = "unknown"


# ═══════════════════════════════════════════════════
#   SYNTHETIC DATA GENERATION
# ═══════════════════════════════════════════════════

def generate_synthetic_data(profile: str, hours: int = 168) -> list:
    data = []
    now = datetime.now().replace(minute=0, second=0, microsecond=0)
    start_ts = now - timedelta(hours=hours)
    rng = np.random.default_rng(seed=42)

    profiles = {
        "industrial": dict(base=500, amp=100, wknd=0.9,  noise=20, anom_rate=0.04),
        "office":     dict(base=150, amp=200, wknd=0.3,  noise=10, anom_rate=0.03),
        "residential":dict(base=40,  amp=30,  wknd=1.05, noise=5,  anom_rate=0.025),
    }
    p = profiles.get(profile, profiles["residential"])

    num_anomalies = max(4, int(hours / 24 * p["anom_rate"] * 24))
    anomaly_indices = set(rng.choice(hours, size=min(num_anomalies, hours), replace=False))

    for i in range(hours):
        ts = start_ts + timedelta(hours=i)
        hour = ts.hour
        day = ts.weekday()

        if profile == "office":
            active = 1.0 if 8 <= hour <= 18 else 0.15
            daily = p["base"] + p["amp"] * active
        elif profile == "industrial":
            shift_dip = 5 * (math.exp(-((hour - 6) ** 2) / 2) + math.exp(-((hour - 14) ** 2) / 2) + math.exp(-((hour - 22) ** 2) / 2))
            daily = p["base"] + p["amp"] * math.sin((hour - 6) * math.pi / 12) - shift_dip
        else:
            morning = 20 * math.exp(-0.5 * ((hour - 8) / 2) ** 2)
            evening = 40 * math.exp(-0.5 * ((hour - 19) / 3) ** 2)
            night_low = -10 * math.exp(-0.5 * ((hour - 3) / 2) ** 2)
            daily = p["base"] + morning + evening + night_low

        wf = p["wknd"] if day >= 5 else 1.0
        seasonal = 3 * math.sin(i / (hours / 3) * math.pi)
        noise = rng.normal(0, p["noise"])
        value = max(1.0, daily * wf + seasonal + noise)

        is_anomaly = i in anomaly_indices
        anomaly_type = None

        if is_anomaly:
            kind = rng.random()
            if kind < 0.4:
                value += (rng.random() * 0.6 + 0.5) * abs(daily)
                anomaly_type = "spike"
            elif kind < 0.7:
                value = max(1.0, value - (rng.random() * 0.5 + 0.3) * abs(daily))
                anomaly_type = "drop"
            else:
                value += (rng.random() * 0.3 + 0.15) * abs(daily)
                anomaly_type = "drift"

        data.append({
            "ts": ts.isoformat(),
            "value": round(float(value), 2),
            "isInjected": is_anomaly,
            "injectedType": anomaly_type,
        })

    return data


# ═══════════════════════════════════════════════════
#   FEATURE ENGINEERING
# ═══════════════════════════════════════════════════

def engineer_features(df: pd.DataFrame) -> np.ndarray:
    """Create multi-dimensional features for ML models."""
    values = df["value"].values
    n = len(values)

    # Base feature: value
    feat_value = values.copy()

    # Time features
    try:
        timestamps = pd.to_datetime(df["ts"].str.replace("Z", "", regex=False), format="mixed", utc=True)
    except Exception:
        timestamps = pd.to_datetime(df["ts"], format="mixed", utc=True)

    hours = timestamps.dt.hour.values.astype(float)
    days = timestamps.dt.dayofweek.values.astype(float)

    # Cyclical encoding
    hour_sin = np.sin(2 * np.pi * hours / 24)
    hour_cos = np.cos(2 * np.pi * hours / 24)
    day_sin = np.sin(2 * np.pi * days / 7)
    day_cos = np.cos(2 * np.pi * days / 7)

    # Rolling statistics
    s = pd.Series(values)
    roll_mean = s.rolling(window=min(24, n), min_periods=1).mean().values
    roll_std = s.rolling(window=min(24, n), min_periods=1).std().fillna(0).values
    diff = s.diff().fillna(0).values

    features = np.column_stack([
        feat_value,
        hour_sin, hour_cos,
        day_sin, day_cos,
        roll_mean,
        roll_std,
        diff,
    ])

    return features


# ═══════════════════════════════════════════════════
#   ML ANOMALY DETECTION
# ═══════════════════════════════════════════════════

def analyze_anomalies(df: pd.DataFrame, method: str, sensitivity: float):
    n = len(df)
    if n < 10:
        return np.zeros(n), np.zeros(n, dtype=bool)

    features = engineer_features(df)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)

    contamination = max(0.005, min(0.5, float(sensitivity)))
    scores = np.zeros(n)
    flags = np.zeros(n, dtype=bool)

    if method == "iforest":
        clf = IsolationForest(contamination=contamination, random_state=42, n_estimators=200, max_features=min(4, scaled.shape[1]))
        clf.fit(scaled)
        raw = -clf.score_samples(scaled)
        scores = _norm(raw)
        flags = clf.predict(scaled) == -1

    elif method == "lof":
        k = min(20, max(2, n // 3))
        clf = LocalOutlierFactor(n_neighbors=k, contamination=contamination, metric="euclidean")
        flags = clf.fit_predict(scaled) == -1
        raw = -clf.negative_outlier_factor_
        scores = _norm(raw)

    elif method == "autoencoder":
        win = min(12, n // 6)
        if win < 3:
            return _zscore_fallback(df["value"].values, contamination)
        vals = scaled[:, 0]
        windows = np.array([vals[i:i + win] for i in range(n - win + 1)])
        nc = max(1, win // 3)
        pca = PCA(n_components=nc)
        pca.fit(windows)
        recon = pca.inverse_transform(pca.transform(windows))
        errors = np.mean((windows - recon) ** 2, axis=1)
        padded = np.zeros(n)
        padded[win - 1:] = errors
        padded[:win - 1] = errors[0]
        scores = _norm(padded)
        thresh = np.percentile(scores, 100 * (1 - contamination))
        flags = scores > thresh

    elif method == "ensemble":
        clf_if = IsolationForest(contamination=contamination, random_state=42, n_estimators=200, max_features=min(4, scaled.shape[1]))
        clf_if.fit(scaled)
        s1 = _norm(-clf_if.score_samples(scaled))

        k = min(20, max(2, n // 3))
        clf_lof = LocalOutlierFactor(n_neighbors=k, contamination=contamination)
        clf_lof.fit_predict(scaled)
        s2 = _norm(-clf_lof.negative_outlier_factor_)

        s3, _ = _zscore_fallback(df["value"].values, contamination)

        scores = (s1 * 0.4 + s2 * 0.4 + s3 * 0.2)
        thresh = np.percentile(scores, 100 * (1 - contamination))
        flags = scores > thresh

    else:  # rolling_zscore
        scores, flags = _zscore_fallback(df["value"].values, contamination)

    return scores, flags


def _norm(arr):
    mn, mx = arr.min(), arr.max()
    return (arr - mn) / (mx - mn + 1e-10)

def _zscore_fallback(values, contamination):
    s = pd.Series(values)
    rm = s.rolling(window=24, min_periods=1).mean()
    rs = s.rolling(window=24, min_periods=1).std().fillna(s.std())
    z = np.abs((s - rm) / (rs + 1e-10))
    scores = _norm(z.values)
    z_thresh = float(np.interp(contamination, [0.01, 0.25], [3.5, 1.5]))
    flags = z.values > z_thresh
    return scores, flags


# ═══════════════════════════════════════════════════
#   ACTIONABLE INSIGHTS ENGINE
# ═══════════════════════════════════════════════════

def get_probable_cause(value, mean, std, hour, profile, atype):
    if profile == "office":
        if (0 <= hour <= 6 or 20 <= hour <= 23) and atype == "spike":
            return "Off-hours equipment left running (HVAC, lights, or servers)"
        if atype == "drop" and 9 <= hour <= 17:
            return "Unexpected daytime power loss — check breaker or UPS"
        if atype == "spike" and 8 <= hour <= 10:
            return "Morning startup surge — staggered equipment boot recommended"
    elif profile == "industrial":
        if atype == "spike" and (6 <= hour <= 8 or 14 <= hour <= 16):
            return "Shift-change startup surge — motor inrush current"
        if atype == "spike":
            return "Heavy machinery fault or compressor overload"
        if atype == "drop":
            return "Production line halt — planned or emergency maintenance"
    else:
        if atype == "spike" and 1 <= hour <= 5:
            return "Unusual night usage — faulty water heater, EV charger, or appliance"
        if atype == "spike" and 18 <= hour <= 21:
            return "Evening peak overload — multiple high-draw appliances"
        if atype == "drop" and 18 <= hour <= 21:
            return "Expected evening peak missing — possible meter/sensor fault"
        if atype == "drop" and 8 <= hour <= 10:
            return "Morning routine missing — possible occupancy change"

    if atype == "spike":
        return "Sudden load surge — investigate high-draw equipment"
    elif atype == "drop":
        return "Unexpected consumption drop — check sensor or grid supply"
    return "Sustained abnormal baseline shift — possible calibration drift"


def generate_recommendations(data_list, anomalies, stats, profile):
    recs = []
    n = len(data_list)
    anom_count = len(anomalies)
    anom_rate = anom_count / max(n, 1) * 100

    # Parse timestamps
    try:
        timestamps = [datetime.fromisoformat(d["ts"].replace("Z", "")) for d in data_list]
    except Exception:
        timestamps = [datetime.now() for _ in data_list]

    # Count anomalies by type
    type_counts = defaultdict(int)
    night_anomalies = 0
    for a in anomalies:
        t = a.get("type", "unknown")
        type_counts[t] += 1
        try:
            h = datetime.fromisoformat(str(a["ts"]).replace("Z", "")).hour
        except Exception:
            h = 12
        if 0 <= h <= 6:
            night_anomalies += 1

    # Overall health
    if anom_rate > 10:
        recs.append({
            "severity": "critical",
            "title": "High Anomaly Rate Detected",
            "text": f"Your anomaly rate is {anom_rate:.1f}% — significantly above the 3% threshold. Immediate equipment inspection recommended.",
            "icon": "alert"
        })
    elif anom_rate > 5:
        recs.append({
            "severity": "warning",
            "title": "Elevated Anomaly Rate",
            "text": f"Anomaly rate of {anom_rate:.1f}% is above normal. Schedule preventive maintenance within 1 week.",
            "icon": "alert"
        })
    else:
        recs.append({
            "severity": "good",
            "title": "Energy Profile Healthy",
            "text": f"Anomaly rate of {anom_rate:.1f}% is within normal bounds. Continue regular monitoring.",
            "icon": "check"
        })

    # Spikes
    if type_counts.get("spike", 0) > 2:
        recs.append({
            "severity": "warning",
            "title": f"{type_counts['spike']} Consumption Spikes Detected",
            "text": "Multiple spikes may indicate failing equipment, loose connections, or HVAC cycling issues. Consider power quality analysis.",
            "icon": "zap"
        })

    # Drops
    if type_counts.get("drop", 0) > 2:
        recs.append({
            "severity": "warning",
            "title": f"{type_counts['drop']} Consumption Drops Found",
            "text": "Repeated drops could indicate intermittent sensor failures, breaker trips, or scheduled shutdowns not matching expected patterns.",
            "icon": "arrow-down"
        })

    # Night anomalies
    if night_anomalies > 1:
        recs.append({
            "severity": "warning",
            "title": f"{night_anomalies} Night-time Anomalies",
            "text": "Unusual activity detected between 12 AM – 6 AM. Check for standby equipment malfunctions or unauthorized usage.",
            "icon": "moon"
        })

    # Peak optimization
    mean_val = stats.get("mean", 0)
    max_val = stats.get("max", 0)
    if max_val > mean_val * 2.5:
        recs.append({
            "severity": "info",
            "title": "Peak Demand Optimization",
            "text": f"Peak ({max_val:.0f} kW) is {max_val/mean_val:.1f}× the average. Consider load balancing or demand response strategies to reduce peak charges.",
            "icon": "trending"
        })

    # Profile-specific
    if profile == "industrial":
        recs.append({
            "severity": "info",
            "title": "Shift-Change Monitoring",
            "text": "Industrial profiles benefit from staggered equipment startup during shift changes to reduce demand spikes.",
            "icon": "clock"
        })
    elif profile == "office":
        recs.append({
            "severity": "info",
            "title": "After-Hours Scheduling",
            "text": "Schedule HVAC and lighting shutdown at building close. Consider occupancy sensors for conference rooms.",
            "icon": "building"
        })
    elif profile == "residential":
        recs.append({
            "severity": "info",
            "title": "Time-of-Use Optimization",
            "text": "Shift high-consumption activities (washing, EV charging) to off-peak hours (10 PM – 6 AM) to reduce costs.",
            "icon": "clock"
        })

    return recs


def compute_health_score(anomalies, data, stats):
    n = len(data)
    if n == 0:
        return 50

    anom_rate = len(anomalies) / n
    critical_count = sum(1 for a in anomalies if a.get("severity") == "critical")
    high_count = sum(1 for a in anomalies if a.get("severity") == "high")

    score = 100
    score -= min(40, anom_rate * 400)          # Up to -40 for anomaly rate
    score -= min(20, critical_count * 5)        # Up to -20 for critical anomalies
    score -= min(15, high_count * 3)            # Up to -15 for high severity

    # Variance penalty
    mean_val = stats.get("mean", 1)
    std_val = stats.get("std", 0)
    cv = std_val / (mean_val + 1e-10)
    if cv > 0.5:
        score -= 10
    elif cv > 0.3:
        score -= 5

    return max(0, min(100, round(score)))


# ═══════════════════════════════════════════════════
#   UTILITY
# ═══════════════════════════════════════════════════

def _safe(v):
    if isinstance(v, (float, np.floating)):
        if math.isnan(v) or math.isinf(v):
            return 0.0
    return float(v) if isinstance(v, np.floating) else v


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
    std = float(df["value"].std())
    q1 = float(df["value"].quantile(0.25))
    q3 = float(df["value"].quantile(0.75))

    stats = {
        "mean": _safe(mean), "std": _safe(std),
        "median": _safe(float(df["value"].median())),
        "q1": _safe(q1), "q3": _safe(q3), "iqr": _safe(q3 - q1),
        "min": _safe(float(df["value"].min())),
        "max": _safe(float(df["value"].max())),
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
                ts_dt = datetime.fromisoformat(str(d["ts"]).replace("Z", ""))
            except Exception:
                ts_dt = datetime.now()

            dev = val - mean
            a_type = "spike" if dev > std * 1.5 else ("drop" if dev < -std * 1.5 else "drift")
            severity = "critical" if scores[i] > 0.8 else ("high" if scores[i] > 0.6 else "medium")
            cause = get_probable_cause(val, mean, std, ts_dt.hour, req.profile, a_type)

            d.update({"type": a_type, "severity": severity, "cause": cause, "index": int(i)})
            anomalies.append(d)

        results.append(d)

    # Compute health score
    health = compute_health_score(anomalies, results, stats)

    return {
        "status": "ok", "data": results, "anomalies": anomalies,
        "stats": stats, "healthScore": health,
    }


@app.post("/api/patterns")
async def api_patterns(req: PatternRequest):
    if not req.data or len(req.data) < 2:
        raise HTTPException(400, "Not enough data")

    records = []
    for d in req.data:
        try:
            ts = datetime.fromisoformat(d.ts.replace("Z", ""))
        except Exception:
            continue
        records.append({"hour": ts.hour, "day": ts.weekday(), "value": d.value})

    pdf = pd.DataFrame(records)

    # Hourly averages (0-23)
    hourly = pdf.groupby("hour")["value"].mean().reindex(range(24), fill_value=0).tolist()

    # Heatmap: 7 days × 24 hours
    heatmap = [[0.0] * 24 for _ in range(7)]
    counts = [[0] * 24 for _ in range(7)]
    for _, r in pdf.iterrows():
        d, h = int(r["day"]), int(r["hour"])
        heatmap[d][h] += r["value"]
        counts[d][h] += 1
    for d in range(7):
        for h in range(24):
            if counts[d][h] > 0:
                heatmap[d][h] = round(heatmap[d][h] / counts[d][h], 2)

    # Day names
    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

    return {
        "status": "ok",
        "hourly": [round(v, 2) for v in hourly],
        "heatmap": heatmap,
        "dayNames": day_names,
    }


@app.post("/api/cost")
async def api_cost(req: CostRequest):
    total_kwh = sum(d.value for d in req.data)
    total_cost = total_kwh * req.rate

    # Anomaly cost (sum of anomalous readings * rate)
    anom_kwh = 0.0
    for i, d in enumerate(req.data):
        if i in req.anomalyIndices:
            anom_kwh += d.value

    anom_cost = anom_kwh * req.rate
    normal_cost = total_cost - anom_cost

    # Daily breakdown
    daily = defaultdict(float)
    for d in req.data:
        try:
            dt = datetime.fromisoformat(d.ts.replace("Z", ""))
            key = dt.strftime("%Y-%m-%d")
        except Exception:
            key = "unknown"
        daily[key] += d.value * req.rate

    daily_list = [{"date": k, "cost": round(v, 2)} for k, v in sorted(daily.items())]

    return {
        "status": "ok",
        "totalKwh": round(total_kwh, 2),
        "totalCost": round(total_cost, 2),
        "anomalyCost": round(anom_cost, 2),
        "normalCost": round(normal_cost, 2),
        "rate": req.rate,
        "currency": "₹",
        "daily": daily_list,
    }


@app.post("/api/recommendations")
async def api_recommendations(req: RecommendationRequest):
    data_list = [d.model_dump() for d in req.data]
    recs = generate_recommendations(data_list, req.anomalies, req.stats, req.profile)
    return {"status": "ok", "recommendations": recs}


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
            start = 1 if lines and ("ts" in lines[0].lower() or "time" in lines[0].lower() or "stamp" in lines[0].lower()) else 0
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
            raise HTTPException(400, "Unsupported format")

        if not data:
            raise HTTPException(400, "No valid data points found")

        req = DetectRequest(data=data, method=method, sensitivity=sensitivity, window=window)
        return await api_detect(req)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, str(e))


# Static files — MUST be LAST
app.mount("/", StaticFiles(directory=str(Path(__file__).parent), html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
