import os
import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import List, Optional

from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

app = FastAPI(title="EnergyGuard API")

# Mount static files for the frontend
# Since index.html is in the same directory, we'll serve it on root
@app.get("/")
async def root():
    return FileResponse("index.html")

app.mount("/static", StaticFiles(directory=".", html=True), name="static")

# Models
class DataPoint(BaseModel):
    ts: str
    value: float
    isInjected: Optional[bool] = False
    injectedType: Optional[str] = None

class DetectRequest(BaseModel):
    data: List[DataPoint]
    method: str
    sensitivity: float
    window: int
    profile: str = "unknown"

def generate_synthetic_data(profile: str, hours: int = 168):
    data = []
    now = datetime.now().replace(minute=0, second=0, microsecond=0)
    start_ts = now - timedelta(hours=hours)

    np.random.seed(42)  # For reproducibility in demo
    
    # Profile characteristics
    if profile == "industrial":
        base_load = 500
        daily_amp = 100
        weekend_factor = 0.9
        noise_level = 20
        anomaly_chance = 0.05
    elif profile == "office":
        base_load = 150
        daily_amp = 200 # Huge drop at night
        weekend_factor = 0.3 # Huge drop on weekends
        noise_level = 10
        anomaly_chance = 0.03
    else: # residential
        base_load = 40
        daily_amp = 30
        weekend_factor = 1.05 # Slightly higher on weekends
        noise_level = 5
        anomaly_chance = 0.02

    # Inject anomalies
    num_anomalies = max(3, int(hours / 24 * anomaly_chance * 24))
    anomaly_indices = set(np.random.choice(hours, num_anomalies, replace=False))
    
    for i in range(hours):
        ts = start_ts + timedelta(hours=i)
        hour = ts.hour
        day = ts.weekday() # 0-6
        
        # Base daily pattern
        if profile == "office":
            # 8 AM to 6 PM is high
            active = 1 if 8 <= hour <= 18 else 0
            daily_pattern = base_load + (daily_amp * active)
        elif profile == "industrial":
            # 3 shifts, relatively flat but with dips during shift changes
            daily_pattern = base_load + daily_amp * np.sin((hour - 6) * np.pi / 12)
        else: # residential
            # Morning and evening peaks
            morning_peak = 20 * np.exp(-0.5 * ((hour - 8) / 2)**2)
            evening_peak = 40 * np.exp(-0.5 * ((hour - 19) / 3)**2)
            daily_pattern = base_load + morning_peak + evening_peak

        # Weekend factor
        is_weekend = day >= 5
        wf = weekend_factor if is_weekend else 1.0
        
        # Noise
        noise = np.random.normal(0, noise_level)
        
        value = max(0, daily_pattern * wf + noise)
        
        is_anomaly = i in anomaly_indices
        anomaly_type = None
        
        if is_anomaly:
            kind = np.random.random()
            if kind < 0.45:
                value += (np.random.random() * 0.5 + 0.5) * daily_pattern # Spike
                anomaly_type = 'spike'
            elif kind < 0.75:
                value = max(0, value - (np.random.random() * 0.5 + 0.3) * daily_pattern) # Drop
                anomaly_type = 'drop'
            else:
                value += (np.random.random() * 0.3 + 0.2) * daily_pattern # Drift
                anomaly_type = 'drift'
                
        data.append({
            "ts": ts.isoformat() + "Z",
            "value": round(float(value), 2),
            "isInjected": is_anomaly,
            "injectedType": anomaly_type
        })
        
    return data

def analyze_anomalies(df, method, sensitivity, profile="unknown"):
    values = df['value'].values.reshape(-1, 1)
    n = len(values)
    
    if n < 10:
        return np.zeros(n), np.zeros(n) # Not enough data
        
    scaler = StandardScaler()
    values_scaled = scaler.fit_transform(values)
    
    scores = np.zeros(n)
    is_anomaly = np.zeros(n, dtype=bool)
    
    # Sensitivity mapped to contamination or threshold
    # sensitivity in UI is 0.01 to 0.25 (1% to 25% expected anomalies)
    contamination = max(0.01, min(0.5, float(sensitivity)))
    
    if method == "iforest":
        clf = IsolationForest(contamination=contamination, random_state=42)
        clf.fit(values_scaled)
        # scores: lower is more anomalous in sklearn, we invert to make higher = anomalous
        raw_scores = -clf.score_samples(values_scaled) 
        # Normalize to 0-1 (roughly)
        scores = (raw_scores - raw_scores.min()) / (raw_scores.max() - raw_scores.min() + 1e-10)
        is_anomaly = clf.predict(values_scaled) == -1
        
    elif method == "lof":
        n_neighbors = min(20, n // 2)
        clf = LocalOutlierFactor(n_neighbors=n_neighbors, contamination=contamination)
        is_anomaly = clf.fit_predict(values_scaled) == -1
        raw_scores = -clf.negative_outlier_factor_
        scores = (raw_scores - raw_scores.min()) / (raw_scores.max() - raw_scores.min() + 1e-10)
        
    elif method == "autoencoder":
        # Using PCA as a simple linear autoencoder
        # We need at least some variance and features, so we use a rolling window approach
        window_size = min(24, n // 4)
        if window_size < 3:
            # Fallback to Z-score if too short
            method = "rolling_zscore"
        else:
            # Create windowed features
            windows = []
            for i in range(n - window_size + 1):
                windows.append(values_scaled[i:i+window_size, 0])
            windows = np.array(windows)
            
            pca = PCA(n_components=max(1, window_size // 2))
            pca.fit(windows)
            reconstructed = pca.inverse_transform(pca.transform(windows))
            
            # MSE per window
            errors = np.mean((windows - reconstructed) ** 2, axis=1)
            
            # Pad scores to match original length (assign error to the end of the window)
            padded_errors = np.zeros(n)
            padded_errors[window_size-1:] = errors
            # Fill the start with the first error
            padded_errors[:window_size-1] = errors[0]
            
            scores = (padded_errors - padded_errors.min()) / (padded_errors.max() - padded_errors.min() + 1e-10)
            threshold = np.percentile(scores, 100 * (1 - contamination))
            is_anomaly = scores > threshold

    elif method == "ensemble":
        # Combine iforest and lof
        clf_if = IsolationForest(contamination=contamination, random_state=42)
        clf_lof = LocalOutlierFactor(n_neighbors=min(20, n // 2), contamination=contamination)
        
        score_if = -clf_if.fit(values_scaled).score_samples(values_scaled)
        score_if = (score_if - score_if.min()) / (score_if.max() - score_if.min() + 1e-10)
        
        clf_lof.fit(values_scaled)
        score_lof = -clf_lof.negative_outlier_factor_
        score_lof = (score_lof - score_lof.min()) / (score_lof.max() - score_lof.min() + 1e-10)
        
        scores = (score_if + score_lof) / 2
        threshold = np.percentile(scores, 100 * (1 - contamination))
        is_anomaly = scores > threshold
        
    else: # rolling_zscore
        # Calculate z-score using a rolling window
        df_series = pd.Series(values[:, 0])
        rolling_mean = df_series.rolling(window=24, min_periods=1).mean()
        rolling_std = df_series.rolling(window=24, min_periods=1).std().fillna(df_series.std())
        
        z_scores = np.abs((df_series - rolling_mean) / (rolling_std + 1e-10))
        scores = z_scores.values / (z_scores.max() + 1e-10)
        
        # Z-score threshold mapping: sensitivity 0.05 -> z=3, 0.25 -> z=1
        z_thresh = np.interp(contamination, [0.01, 0.25], [3.5, 1.5])
        is_anomaly = z_scores.values > z_thresh
        
    return scores, is_anomaly

def get_probable_cause(value, mean, std, hour, profile, anomaly_type):
    dev = (value - mean) / (std + 1e-10)
    
    if profile == "office":
        if 0 <= hour <= 5 or 20 <= hour <= 23:
            if dev > 0: return "Off-hours equipment running (HVAC/Lights left on)"
        elif anomaly_type == "drop" and 9 <= hour <= 17:
            return "Unexpected power loss or server cluster shutdown"
            
    elif profile == "industrial":
        if anomaly_type == "spike":
            return "Heavy machinery simultaneous startup / motor fault"
        if anomaly_type == "drop":
            return "Production line halt or planned maintenance"
            
    else: # residential
        if anomaly_type == "spike" and (1 <= hour <= 5):
            return "Unusual night activity (EV charger or faulty appliance)"
        if anomaly_type == "drop" and (18 <= hour <= 21):
            return "Expected evening peak missing (sensor fault or outage)"
            
    # Generic fallbacks
    if anomaly_type == "spike":
        return "Sudden load surge (possible faulty appliance)"
    elif anomaly_type == "drop":
        return "Unexpected consumption drop (sensor error or shutdown)"
    else:
        return "Sustained abnormal baseline shift"

@app.get("/api/generate")
async def api_generate(profile: str = "residential", windowHours: int = 168):
    data = generate_synthetic_data(profile, windowHours)
    return {"status": "ok", "data": data}

@app.post("/api/detect")
async def api_detect(req: DetectRequest):
    if not req.data:
        return {"status": "error", "message": "No data provided"}
        
    df = pd.DataFrame([d.model_dump() for d in req.data])
    
    # Process
    scores, is_anomaly = analyze_anomalies(df, req.method, req.sensitivity, req.profile)
    
    # Stats
    mean = df['value'].mean()
    std = df['value'].std()
    q1 = df['value'].quantile(0.25)
    q3 = df['value'].quantile(0.75)
    
    stats = {
        "mean": mean,
        "std": std,
        "median": df['value'].median(),
        "q1": q1,
        "q3": q3,
        "iqr": q3 - q1,
        "min": df['value'].min(),
        "max": df['value'].max(),
    }
    
    anomalies = []
    
    # Add results back to data
    results = []
    for i, row in df.iterrows():
        d = row.to_dict()
        d["_flagged"] = bool(is_anomaly[i])
        d["zScore"] = float(scores[i]) # Using zScore field name for UI compatibility, though it's a generic score
        
        if d["_flagged"]:
            val = d["value"]
            ts = datetime.fromisoformat(d["ts"].replace('Z', '+00:00'))
            
            # Determine type
            dev = val - mean
            if dev > std * 1.5: a_type = 'spike'
            elif dev < -std * 1.5: a_type = 'drop'
            else: a_type = 'drift'
            
            # Determine severity
            if scores[i] > 0.8: severity = 'critical'
            elif scores[i] > 0.6: severity = 'high'
            else: severity = 'medium'
            
            cause = get_probable_cause(val, mean, std, ts.hour, req.profile, a_type)
            
            anom_obj = {
                **d,
                "type": a_type,
                "severity": severity,
                "cause": cause,
                "index": i
            }
            anomalies.append(anom_obj)
            d = anom_obj # update the item in the list
            
        results.append(d)
        
    return {
        "status": "ok",
        "data": results,
        "anomalies": anomalies,
        "stats": stats
    }

@app.post("/api/upload")
async def api_upload(
    file: UploadFile = File(...),
    method: str = Form("rolling_zscore"),
    sensitivity: float = Form(0.05),
    window: int = Form(24)
):
    content = await file.read()
    filename = file.filename.lower()
    
    try:
        if filename.endswith('.csv') or filename.endswith('.txt'):
            # Basic CSV parsing
            lines = content.decode('utf-8').splitlines()
            data = []
            
            # Try to find header
            start_idx = 0
            if 'ts' in lines[0].lower() or 'time' in lines[0].lower():
                start_idx = 1
                
            for line in lines[start_idx:]:
                if not line.strip(): continue
                parts = line.split(',')
                if len(parts) >= 2:
                    ts_str, val_str = parts[0].strip(), parts[1].strip()
                    try:
                        # Try parsing as ISO
                        try:
                            # Try to standardize ts
                            datetime.fromisoformat(ts_str.replace('Z', ''))
                            ts = ts_str
                        except ValueError:
                            # Fallback: assume it's something js can parse or simple date
                            ts = ts_str
                        
                        val = float(val_str)
                        data.append({"ts": ts, "value": val})
                    except ValueError:
                        continue
                        
        elif filename.endswith('.json'):
            raw_json = json.loads(content.decode('utf-8'))
            data = []
            for item in raw_json:
                ts = item.get('ts') or item.get('timestamp') or item.get('time')
                val = item.get('value') or item.get('val')
                if ts and val is not None:
                    data.append({"ts": str(ts), "value": float(val)})
        else:
            raise HTTPException(status_code=400, detail="Unsupported file format")
            
        if not data:
            raise HTTPException(status_code=400, detail="No valid data points found in file")
            
        # Run detection
        req = DetectRequest(
            data=data,
            method=method,
            sensitivity=sensitivity,
            window=window,
            profile="unknown"
        )
        return await api_detect(req)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
