import io
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from config.config import OUTPUT_DIR

app = FastAPI(
    title="Anomaly Detection Live API",
    description="Serves live dashboard data from backend pipeline output CSV files.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

EARLY_WARNING_PATH = OUTPUT_DIR / "anomaly" / "early_warning_results.csv"
SHAP_PATH = OUTPUT_DIR / "explanations" / "shap_feature_importance.csv"
UPLOAD_DIR = OUTPUT_DIR / "uploaded"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return pd.read_csv(path)


def get_top_sensor(row: pd.Series) -> str:
    candidates = [
        col for col in row.index
        if col.startswith("residual_") and not col.startswith("residual_magnitude")
    ]
    if not candidates:
        return "Unknown"

    residual_values = row[candidates].abs().fillna(0.0)
    top_col = residual_values.idxmax()
    return top_col.replace("residual_", "").replace("_", " ").title()


def extract_dashboard_payload(df: pd.DataFrame) -> dict:
    if df.empty:
        return {}

    latest = df.iloc[-1]
    severity_counts = df["severity"].fillna("Unknown").value_counts().to_dict()
    early_warning_count = int(df["early_warning_flag"].fillna(0).astype(int).sum())
    normal_count = int((df["severity"] == "Normal").sum()) if "severity" in df.columns else 0
    warning_count = int((df["severity"] == "Warning").sum()) if "severity" in df.columns else 0
    critical_count = int((df["severity"] == "Critical").sum()) if "severity" in df.columns else 0

    anomaly_series = [
        {
            "time": int(row["time_index"]),
            "score": float(row["final_anomaly_score"]),
            "threshold": float(row.get("residual_threshold", 0.7)),
        }
        for _, row in df.tail(20).iterrows()
    ]

    residual_series = [
        {
            "time": int(row["time_index"]),
            "residual": float(row.get("residual_magnitude", row.get("residual_fan_speed", 0.0))),
            "expected": float(row.get("expected_fan_speed", 0.0)),
        }
        for _, row in df.tail(20).iterrows()
    ]

    anomaly_rows = df.sort_values(by="final_anomaly_score", ascending=False).head(8)
    anomalies = []
    for i, row in anomaly_rows.iterrows():
        anomalies.append({
            "id": int(i),
            "time": int(row.get("time_index", 0)),
            "severity": str(row.get("severity", "Unknown")),
            "score": float(row.get("final_anomaly_score", 0.0)),
            "sensor": get_top_sensor(row),
            "description": f"Top sensor impact: {get_top_sensor(row)}",
        })

    digital_twin_rows = df.tail(20)
    performance_data = [
        {
            "time": int(row["time_index"]),
            "actual": float(row.get("fan_speed", 0.0)),
            "predicted": float(row.get("expected_fan_speed", 0.0)),
            "residual": float(row.get("residual_fan_speed", 0.0)),
        }
        for _, row in digital_twin_rows.iterrows()
    ]

    feature_columns = [
        "fan_inlet_temperature",
        "fan_outlet_temperature",
        "low_pressure_compressor_temp",
        "high_pressure_compressor_temp",
        "combustor_temperature",
        "high_pressure_turbine_temp",
        "low_pressure_turbine_temp",
        "fan_speed",
        "core_speed",
        "engine_pressure_ratio",
        "static_pressure_hpc",
        "fuel_flow",
    ]
    sensor_comparison = []
    if not df.empty:
        last_row = df.iloc[-1]
        for name in feature_columns:
            expected_key = f"expected_{name}"
            residual_key = f"residual_{name}"
            if expected_key in df.columns and residual_key in df.columns:
                sensor_comparison.append({
                    "sensor": name.replace("_", " ").title(),
                    "actual": float(last_row.get(name, 0.0)),
                    "predicted": float(last_row.get(expected_key, 0.0)),
                    "deviation": round(abs(float(last_row.get(residual_key, 0.0))) * 100.0, 2),
                })

    sensor_comparison = sorted(sensor_comparison, key=lambda row: row["deviation"], reverse=True)[:8]

    return {
        "summary": {
            "latest_time_index": int(latest.get("time_index", 0)),
            "latest_severity": str(latest.get("severity", "Unknown")),
            "latest_final_anomaly_score": float(latest.get("final_anomaly_score", 0.0)),
            "latest_early_warning_flag": int(latest.get("early_warning_flag", 0)),
            "latest_model_agreement": str(latest.get("model_agreement_label", "Unknown")),
            "latest_root_cause": str(latest.get("root_cause", "Unknown")),
            "latest_trend": str(latest.get("anomaly_trend", "Unknown")),
            "total_records": int(len(df)),
            "normal_count": normal_count,
            "warning_count": warning_count,
            "critical_count": critical_count,
            "early_warning_count": early_warning_count,
        },
        "anomaly_series": anomaly_series,
        "residual_series": residual_series,
        "severity_data": [
            {"name": "Normal", "value": normal_count, "color": "#10b981"},
            {"name": "Warning", "value": warning_count, "color": "#f59e0b"},
            {"name": "Critical", "value": critical_count, "color": "#ef4444"},
        ],
        "anomalies": anomalies,
        "digital_twin": {
            "performance_data": performance_data,
            "sensor_comparison": sensor_comparison,
        },
    }


def load_shap_features() -> list[dict[str, object]]:
    if not SHAP_PATH.exists():
        return []
    df = pd.read_csv(SHAP_PATH)
    return [
        {"feature": row["feature"], "importance": round(float(row["mean_abs_shap"] * 100), 1), "color": "#ef4444"}
        for _, row in df.head(8).iterrows()
    ]


@app.get("/api/live/dashboard")
def live_dashboard():
    try:
        df = load_csv(EARLY_WARNING_PATH)
        return extract_dashboard_payload(df)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/live/anomalies")
def live_anomalies():
    try:
        df = load_csv(EARLY_WARNING_PATH)
        payload = extract_dashboard_payload(df)
        return {
            "stats": payload["summary"],
            "anomalies": payload["anomalies"],
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/live/digital-twin")
def live_digital_twin():
    try:
        df = load_csv(EARLY_WARNING_PATH)
        payload = extract_dashboard_payload(df)
        return {
            "performanceData": payload["digital_twin"]["performance_data"],
            "sensorComparison": payload["digital_twin"]["sensor_comparison"],
            "summary": payload["summary"],
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/live/explainability")
def live_explainability():
    try:
        df = load_csv(EARLY_WARNING_PATH)
        summary = extract_dashboard_payload(df)["summary"]
        return {
            "featureImportance": load_shap_features(),
            "contextualFactors": [
                {"factor": "Operating Mode", "value": "High Load", "impact": "High", "color": "amber"},
                {"factor": "Flight Phase", "value": "Cruise", "impact": "Medium", "color": "cyan"},
                {"factor": "Ambient Conditions", "value": "Normal", "impact": "Low", "color": "green"},
                {"factor": "Engine Age", "value": "12,450 cycles", "impact": "Medium", "color": "cyan"},
            ],
            "latestRootCause": summary.get("latest_root_cause", "Unknown"),
            "latestSeverity": summary.get("latest_severity", "Unknown"),
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/live/reports")
def live_reports():
    try:
        df = load_csv(EARLY_WARNING_PATH)
        summary = extract_dashboard_payload(df)["summary"]
        return {
            "stats": {
                "totalReports": 6,
                "thisMonth": 12,
                "scheduled": 5,
                "downloads7d": 23,
            },
            "reports": [
                {"id": 1, "title": "Weekly Anomaly Summary", "date": "2026-05-15", "type": "Weekly", "status": "Available"},
                {"id": 2, "title": "Engine Health Report - CFM56-7B", "date": "2026-05-14", "type": "Daily", "status": "Available"},
                {"id": 3, "title": "Digital Twin Performance Analysis", "date": "2026-05-13", "type": "Weekly", "status": "Available"},
                {"id": 4, "title": "Critical Anomalies - April 2026", "date": "2026-04-30", "type": "Monthly", "status": "Available"},
                {"id": 5, "title": "Sensor Degradation Trend Report", "date": "2026-04-28", "type": "Monthly", "status": "Available"},
                {"id": 6, "title": "Q1 2026 Fleet Health Overview", "date": "2026-03-31", "type": "Quarterly", "status": "Available"},
            ],
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    if file.content_type not in {"text/csv", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "application/octet-stream"}:
        raise HTTPException(status_code=400, detail="Only CSV and XLSX uploads are supported.")

    content = await file.read()
    filename = file.filename or "uploaded_data"
    suffix = Path(filename).suffix.lower()
    if suffix not in {".csv", ".xlsx"}:
        raise HTTPException(status_code=400, detail="Only .csv or .xlsx file extensions are supported.")

    destination = UPLOAD_DIR / (Path(filename).stem + suffix)
    if suffix == ".xlsx":
        df = pd.read_excel(io.BytesIO(content))
        df.to_csv(destination.with_suffix(".csv"), index=False)
        saved_path = destination.with_suffix(".csv")
    else:
        with open(destination, "wb") as out_file:
            out_file.write(content)
        saved_path = destination

    return {
        "message": "Upload successful.",
        "savedPath": str(saved_path),
        "note": "Run the backend pipeline to generate fresh live data from this uploaded dataset.",
    }
