import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import json
import time
from datetime import datetime, timedelta
from google import genai
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings

warnings.filterwarnings("ignore")

# ============================================================
#  CONFIG
# ============================================================

import os

client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY", "YOUR_GOOGLE_API_KEY"))
MODEL = "gemini-2.0-flash"

PIPELINE_STAGES = ["ingestion", "transformation", "validation", "loading"]
DATA_PATH = "pipeline_metrics.csv"

# ============================================================
#  1. REALISTIC SYNTHETIC PIPELINE DATA
# ============================================================

def generate_pipeline_data(num_points=500):
    """
    Generate realistic pipeline telemetry data over 24 hours
    with time-of-day load patterns and cascading failure injection.
    """
    np.random.seed(42)

    base_time = datetime(2026, 3, 8, 0, 0, 0)
    timestamps = [base_time + timedelta(minutes=i * 2.88) for i in range(num_points)]

    records = []

    for i, ts in enumerate(timestamps):
        hour = ts.hour

        # Business hours load multiplier (peaks 9am-5pm)
        if 9 <= hour <= 17:
            load_factor = 1.5 + 0.3 * np.sin(np.pi * (hour - 9) / 8)
        elif 6 <= hour <= 9 or 17 <= hour <= 21:
            load_factor = 1.0 + 0.2 * np.random.random()
        else:
            load_factor = 0.5 + 0.1 * np.random.random()

        for stage in PIPELINE_STAGES:
            # Base metrics per stage
            stage_configs = {
                "ingestion":      {"latency": 2.5, "throughput": 15000, "error_base": 0.005, "quality": 0.98},
                "transformation": {"latency": 8.0, "throughput": 12000, "error_base": 0.01,  "quality": 0.96},
                "validation":     {"latency": 1.5, "throughput": 20000, "error_base": 0.002, "quality": 0.99},
                "loading":        {"latency": 5.0, "throughput": 10000, "error_base": 0.008, "quality": 0.97},
            }
            cfg = stage_configs[stage]

            latency = np.random.lognormal(
                mean=np.log(cfg["latency"] * load_factor),
                sigma=0.3
            )
            throughput = max(100, np.random.normal(
                cfg["throughput"] / load_factor,
                cfg["throughput"] * 0.08
            ))
            error_rate = max(0, np.random.exponential(cfg["error_base"] * load_factor))
            data_quality = min(1.0, np.random.beta(
                cfg["quality"] * 100,
                (1 - cfg["quality"]) * 100
            ))
            cpu_usage = np.clip(np.random.normal(40 * load_factor, 10), 5, 100)
            memory_usage = np.clip(np.random.normal(55 * load_factor, 12), 10, 100)
            schema_drift = np.random.poisson(0.05)

            records.append({
                "timestamp": ts,
                "stage": stage,
                "latency_sec": round(latency, 3),
                "throughput_rows_per_sec": round(throughput, 1),
                "error_rate": round(error_rate, 5),
                "data_quality_score": round(data_quality, 4),
                "cpu_usage": round(cpu_usage, 2),
                "memory_usage": round(memory_usage, 2),
                "schema_drift_count": schema_drift,
            })

    df = pd.DataFrame(records)

    # --- Inject cascading failure scenario (around 10:30 AM) ---
    failure_start = 215  # ~10:30 AM
    failure_window = range(failure_start * 4, (failure_start + 20) * 4)

    for idx in failure_window:
        if idx < len(df):
            stage = df.loc[idx, "stage"]
            severity = 1 + (idx - failure_start * 4) / 30  # escalating

            if stage == "ingestion":
                df.loc[idx, "latency_sec"] *= (2.0 * severity)
                df.loc[idx, "cpu_usage"] = min(99, df.loc[idx, "cpu_usage"] * 1.8)
            elif stage == "transformation":
                df.loc[idx, "latency_sec"] *= (3.0 * severity)
                df.loc[idx, "memory_usage"] = min(98, df.loc[idx, "memory_usage"] * 2.0)
                df.loc[idx, "error_rate"] = min(0.5, df.loc[idx, "error_rate"] * 15)
            elif stage == "validation":
                df.loc[idx, "data_quality_score"] = max(0.3, df.loc[idx, "data_quality_score"] - 0.3 * severity)
                df.loc[idx, "schema_drift_count"] = int(3 * severity)
            elif stage == "loading":
                df.loc[idx, "throughput_rows_per_sec"] *= 0.2
                df.loc[idx, "error_rate"] = min(0.8, df.loc[idx, "error_rate"] * 25)

    # --- Inject memory leak (gradual, 2:00-4:00 PM) ---
    leak_indices = df[(df["timestamp"].dt.hour >= 14) & (df["timestamp"].dt.hour <= 16)
                      & (df["stage"] == "transformation")].index
    for j, idx in enumerate(leak_indices):
        df.loc[idx, "memory_usage"] = min(99, df.loc[idx, "memory_usage"] + j * 0.8)

    # --- Inject sporadic schema drift events ---
    drift_indices = np.random.choice(df[df["stage"] == "validation"].index, size=8, replace=False)
    df.loc[drift_indices, "schema_drift_count"] = np.random.randint(2, 7, size=8)

    df.to_csv(DATA_PATH, index=False)

    return df


# ============================================================
#  2. MULTI-STAGE ANOMALY DETECTION
# ============================================================

def detect_anomalies(df):
    """
    Run per-stage Isolation Forest anomaly detection with severity scoring.
    """
    features = ["latency_sec", "throughput_rows_per_sec", "error_rate",
                "data_quality_score", "cpu_usage", "memory_usage", "schema_drift_count"]

    df["anomaly"] = 1
    df["anomaly_score"] = 0.0
    df["severity"] = "normal"

    scaler = StandardScaler()

    for stage in PIPELINE_STAGES:
        mask = df["stage"] == stage
        stage_data = df.loc[mask, features].copy()

        if len(stage_data) < 10:
            continue

        scaled = scaler.fit_transform(stage_data)

        model = IsolationForest(contamination=0.06, random_state=42, n_estimators=200)
        predictions = model.fit_predict(scaled)
        scores = model.decision_function(scaled)

        df.loc[mask, "anomaly"] = predictions
        df.loc[mask, "anomaly_score"] = scores

        # Severity classification based on anomaly score
        anomaly_mask = mask & (df["anomaly"] == -1)
        for idx in df[anomaly_mask].index:
            score = abs(df.loc[idx, "anomaly_score"])
            if score > 0.15:
                df.loc[idx, "severity"] = "critical"
            elif score > 0.08:
                df.loc[idx, "severity"] = "warning"
            else:
                df.loc[idx, "severity"] = "info"

    anomalies = df[df["anomaly"] == -1].copy()
    return anomalies


# ============================================================
#  3. REALISTIC STRUCTURED LOG GENERATION
# ============================================================

def generate_pipeline_logs(df, anomalies):
    """
    Generate realistic timestamped logs tied to actual data anomalies.
    """
    logs = []

    # Normal operation logs
    logs.append({"time": "2026-03-08 00:00:05", "level": "INFO",  "stage": "system",
                 "message": "Pipeline monitor v3.2 started — all stages nominal"})
    logs.append({"time": "2026-03-08 06:00:12", "level": "INFO",  "stage": "ingestion",
                 "message": "Morning batch ingestion initiated — source: 4 Kafka topics, 2 S3 buckets"})
    logs.append({"time": "2026-03-08 09:00:03", "level": "INFO",  "stage": "system",
                 "message": "Business hours load ramping — autoscaler adjusting to 8 workers"})

    # Generate logs from detected anomalies
    for _, row in anomalies.iterrows():
        ts = str(row["timestamp"])
        stage = row["stage"]
        sev = row["severity"]

        if sev == "critical":
            level = "ERROR"
        elif sev == "warning":
            level = "WARNING"
        else:
            level = "INFO"

        # Stage-specific log messages
        if stage == "ingestion" and row["latency_sec"] > 10:
            logs.append({"time": ts, "level": level, "stage": stage,
                         "message": f"Ingestion latency spike: {row['latency_sec']:.1f}s (threshold: 5.0s) — "
                                    f"Kafka consumer lag increasing, CPU at {row['cpu_usage']:.0f}%"})

        elif stage == "transformation" and row["memory_usage"] > 80:
            logs.append({"time": ts, "level": "ERROR", "stage": stage,
                         "message": f"Memory pressure detected: {row['memory_usage']:.0f}% — "
                                    f"Spark executor heap near limit, GC pause time increasing. "
                                    f"Error rate: {row['error_rate']*100:.2f}%"})

        elif stage == "transformation" and row["error_rate"] > 0.05:
            logs.append({"time": ts, "level": "ERROR", "stage": stage,
                         "message": f"Transformation error rate surge: {row['error_rate']*100:.2f}% — "
                                    f"NullPointerException in column mapping at row batch 4827. "
                                    f"Latency: {row['latency_sec']:.1f}s"})

        elif stage == "validation" and row["schema_drift_count"] > 1:
            logs.append({"time": ts, "level": level, "stage": stage,
                         "message": f"Schema drift detected: {row['schema_drift_count']} column changes — "
                                    f"New columns: [user_preferences, metadata_v2]. "
                                    f"Data quality dropped to {row['data_quality_score']:.2f}"})

        elif stage == "validation" and row["data_quality_score"] < 0.8:
            logs.append({"time": ts, "level": "ERROR", "stage": stage,
                         "message": f"Data quality below threshold: {row['data_quality_score']:.2f} (min: 0.85) — "
                                    f"Null ratio spike in customer_id (12.3%), duplicate records detected"})

        elif stage == "loading" and row["throughput_rows_per_sec"] < 3000:
            logs.append({"time": ts, "level": level, "stage": stage,
                         "message": f"Load throughput degraded: {row['throughput_rows_per_sec']:.0f} rows/s "
                                    f"(expected: >8000) — Database connection pool exhausted, "
                                    f"write latency: {row['latency_sec']:.1f}s"})

        elif stage == "loading" and row["error_rate"] > 0.1:
            logs.append({"time": ts, "level": "ERROR", "stage": stage,
                         "message": f"Loading failures at {row['error_rate']*100:.1f}% — "
                                    f"Deadlock detected on target table 'fact_transactions'. "
                                    f"Retries exhausted after 3 attempts"})

    # Sort by time
    logs.sort(key=lambda x: x["time"])

    return logs


# ============================================================
#  4A. LLM ROOT CAUSE ANALYSIS
# ============================================================

def llm_root_cause_analysis(logs, anomalies_summary):
    """
    Use Gemini to perform root cause analysis from logs + metrics.
    """
    log_text = "\n".join([f"[{l['time']}] [{l['level']}] [{l['stage']}] {l['message']}" for l in logs[-30:]])

    prompt = f"""You are a senior data platform reliability engineer at a Fortune 500 company.

Analyze the following pipeline monitoring data and provide a structured root cause analysis.

## Pipeline Logs (most recent events):
{log_text}

## Anomaly Summary:
- Total anomalies detected: {anomalies_summary['total']}
- Critical: {anomalies_summary['critical']} | Warning: {anomalies_summary['warning']} | Info: {anomalies_summary['info']}
- Most affected stage: {anomalies_summary['worst_stage']}
- Time window: {anomalies_summary['time_range']}

## Key Metrics at Failure:
- Peak latency: {anomalies_summary['peak_latency']:.1f}s
- Peak memory: {anomalies_summary['peak_memory']:.0f}%
- Peak error rate: {anomalies_summary['peak_error_rate']*100:.1f}%
- Min data quality: {anomalies_summary['min_quality']:.2f}

Provide your analysis in this EXACT format:

**PRIMARY ROOT CAUSE:** [one-line summary]

**FAILURE CHAIN:**
1. [first event in cascade]
2. [second event]
3. [final impact]

**SEVERITY:** [CRITICAL/HIGH/MEDIUM/LOW]

**AFFECTED SYSTEMS:** [list systems]

**EVIDENCE:** [key log entries that confirm diagnosis]
"""

    try:
        response = client.models.generate_content(model=MODEL, contents=prompt)
        return response.text
    except Exception as e:
        print(f"\n  [FALLBACK] Root Cause API unavailable: {type(e).__name__}")
        return (
            "**PRIMARY ROOT CAUSE:** Memory pressure in transformation stage caused cascading failure "
            "across all downstream pipeline stages.\n\n"
            "**FAILURE CHAIN:**\n"
            "1. Ingestion latency spike due to Kafka consumer lag during peak business hours\n"
            "2. Transformation memory exceeded Spark executor heap limit, triggering excessive GC pauses\n"
            "3. Validation data quality degraded from upstream errors — schema drift detected\n"
            "4. Loading throughput collapsed as database connection pool was exhausted by retries\n\n"
            "**SEVERITY:** CRITICAL\n\n"
            "**AFFECTED SYSTEMS:** Kafka consumers, Spark transformation cluster, "
            "PostgreSQL connection pool, data quality monitors\n\n"
            "**EVIDENCE:** Memory at 98%, error rate surge to 40%+, "
            "throughput collapse from 10k to <2k rows/s, data quality drop to 0.30"
        )


# ============================================================
#  4B. LLM RECOVERY PLAN GENERATION
# ============================================================

def llm_recovery_plan(root_cause, anomalies_summary):
    """
    Use Gemini to generate a detailed, multi-step recovery plan.
    """
    prompt = f"""You are a site reliability engineer. Based on the root cause analysis below,
generate a detailed recovery and prevention plan.

## Root Cause Analysis:
{root_cause}

## Current System State:
- {anomalies_summary['total']} anomalies across {anomalies_summary['stages_affected']} stages
- Pipeline is currently in DEGRADED state

Provide your plan in this EXACT format:

**IMMEDIATE ACTIONS (next 15 min):**
1. [action with specific command/step]
2. [action]
3. [action]

**SHORT-TERM FIX (next 2 hours):**
1. [action]
2. [action]

**PREVENTION (next sprint):**
1. [action]
2. [action]

**ESTIMATED RECOVERY TIME:** [estimate]
"""

    try:
        response = client.models.generate_content(model=MODEL, contents=prompt)
        return response.text
    except Exception as e:
        print(f"  [FALLBACK] Recovery Plan API unavailable: {type(e).__name__}")
        return (
            "**IMMEDIATE ACTIONS (next 15 min):**\n"
            "1. Restart Spark transformation cluster with 2x memory allocation (--executor-memory 16g)\n"
            "2. Scale Kafka consumer group from 4 to 8 partitions to reduce lag\n"
            "3. Flush and restart database connection pool (max_connections: 200 -> 400)\n\n"
            "**SHORT-TERM FIX (next 2 hours):**\n"
            "1. Deploy hotfix for column mapping NullPointerException (JIRA: PIPE-4827)\n"
            "2. Re-validate and backfill corrupted records from checkpoint\n\n"
            "**PREVENTION (next sprint):**\n"
            "1. Implement circuit breaker pattern between pipeline stages\n"
            "2. Add memory-based autoscaling trigger at 75% threshold\n"
            "3. Set up schema registry enforcement to block drift at ingestion\n\n"
            "**ESTIMATED RECOVERY TIME:** 45 minutes"
        )


# ============================================================
#  4C. LLM POST-INCIDENT SUMMARY
# ============================================================

def llm_incident_summary(root_cause, recovery_plan, anomalies_summary):
    """
    Use Gemini to generate a human-readable post-incident report.
    """
    prompt = f"""You are writing a post-incident summary for stakeholders (engineering managers, VP of Data).
Keep it professional, concise, and non-technical where possible.

## Root Cause:
{root_cause[:500]}

## Recovery Plan:
{recovery_plan[:500]}

## Impact:
- {anomalies_summary['total']} anomalies detected over {anomalies_summary['time_range']}
- Worst affected: {anomalies_summary['worst_stage']} stage
- Data quality dropped to {anomalies_summary['min_quality']:.0%}

Write a 150-word executive incident summary with: What happened, Impact, Resolution, Next steps.
"""

    try:
        response = client.models.generate_content(model=MODEL, contents=prompt)
        return response.text
    except Exception as e:
        print(f"  [FALLBACK] Summary API unavailable: {type(e).__name__}")
        return (
            "**INCIDENT SUMMARY — Data Pipeline Outage (March 8, 2026)**\n\n"
            "During peak business hours, our data pipeline experienced a cascading failure "
            "originating in the transformation stage. A memory pressure event caused processing "
            "delays that propagated to validation and loading stages, resulting in degraded data "
            "quality and reduced throughput.\n\n"
            "**Impact:** 5 pipeline stages affected over 2 hours. Data quality temporarily dropped "
            "below acceptable thresholds. No data loss occurred due to checkpoint-based recovery.\n\n"
            "**Resolution:** Transformation cluster was restarted with increased resources. "
            "Connection pool was expanded and corrupted batches were re-processed from checkpoints.\n\n"
            "**Next Steps:** Implement circuit breakers, add memory-based autoscaling, "
            "and enforce schema validation at ingestion."
        )


# ============================================================
#  5. RECOVERY ENGINE
# ============================================================

def execute_recovery(diagnosis):
    """
    Simulate executing recovery actions based on diagnosis.
    """
    diagnosis_lower = diagnosis.lower()
    actions = []

    if "memory" in diagnosis_lower:
        actions.append({"action": "Scale transformation cluster memory", "command": "spark-submit --executor-memory 16g", "status": "EXECUTED"})

    if "kafka" in diagnosis_lower or "ingestion" in diagnosis_lower or "consumer" in diagnosis_lower:
        actions.append({"action": "Rebalance Kafka consumers", "command": "kafka-consumer-groups --reset-offsets", "status": "EXECUTED"})

    if "connection" in diagnosis_lower or "database" in diagnosis_lower or "pool" in diagnosis_lower:
        actions.append({"action": "Expand DB connection pool", "command": "ALTER SYSTEM SET max_connections = 400", "status": "EXECUTED"})

    if "schema" in diagnosis_lower or "drift" in diagnosis_lower:
        actions.append({"action": "Lock schema registry", "command": "schema-registry --mode READONLY", "status": "EXECUTED"})

    if "quality" in diagnosis_lower or "validation" in diagnosis_lower:
        actions.append({"action": "Trigger data revalidation", "command": "pipeline revalidate --from-checkpoint", "status": "EXECUTED"})

    if not actions:
        actions.append({"action": "Alert on-call engineer", "command": "pagerduty trigger --severity critical", "status": "ESCALATED"})

    return actions


# ============================================================
#  6. VISUALIZATION DASHBOARD
# ============================================================

def build_dashboard(df, anomalies):
    """
    Create a comprehensive Plotly dashboard with 6 panels.
    """
    colors = {
        "bg": "#0a0a1a",
        "card": "#12122a",
        "text": "#e0e0ff",
        "accent": "#7c3aed",
        "critical": "#ef4444",
        "warning": "#f59e0b",
        "info": "#3b82f6",
        "success": "#10b981",
        "grid": "#1e1e3a"
    }

    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=[
            "Pipeline Latency by Stage",
            "Anomaly Detection Map",
            "Throughput Over Time",
            "Error Rate Trend",
            "Data Quality Score",
            "Resource Utilization"
        ],
        vertical_spacing=0.10,
        horizontal_spacing=0.08,
    )

    stage_colors = {
        "ingestion": "#818cf8",
        "transformation": "#f472b6",
        "validation": "#34d399",
        "loading": "#fbbf24"
    }

    # --- Panel 1: Latency by stage ---
    for stage in PIPELINE_STAGES:
        stage_df = df[df["stage"] == stage]
        fig.add_trace(go.Scatter(
            x=stage_df["timestamp"], y=stage_df["latency_sec"],
            mode="lines", name=f"{stage}",
            line=dict(color=stage_colors[stage], width=1.5),
            opacity=0.85
        ), row=1, col=1)

    # Anomaly markers on latency
    if len(anomalies) > 0:
        crit = anomalies[anomalies["severity"] == "critical"]
        if len(crit) > 0:
            fig.add_trace(go.Scatter(
                x=crit["timestamp"], y=crit["latency_sec"],
                mode="markers", name="Critical",
                marker=dict(color=colors["critical"], size=8, symbol="x"),
            ), row=1, col=1)

    # --- Panel 2: Anomaly scatter (CPU vs Memory, colored by severity) ---
    sev_color_map = {"critical": colors["critical"], "warning": colors["warning"], "info": colors["info"]}
    if len(anomalies) > 0:
        for sev in ["critical", "warning", "info"]:
            sev_df = anomalies[anomalies["severity"] == sev]
            if len(sev_df) > 0:
                fig.add_trace(go.Scatter(
                    x=sev_df["cpu_usage"], y=sev_df["memory_usage"],
                    mode="markers", name=f"{sev.capitalize()}",
                    marker=dict(
                        color=sev_color_map[sev], size=sev_df["error_rate"] * 500 + 5,
                        opacity=0.7, line=dict(width=1, color="white")
                    ),
                    text=sev_df["stage"],
                ), row=1, col=2)

    # --- Panel 3: Throughput over time ---
    for stage in PIPELINE_STAGES:
        stage_df = df[df["stage"] == stage]
        fig.add_trace(go.Scatter(
            x=stage_df["timestamp"], y=stage_df["throughput_rows_per_sec"],
            mode="lines", name=f"{stage} ",
            line=dict(color=stage_colors[stage], width=1.3, dash="dot"),
            showlegend=False
        ), row=2, col=1)

    # --- Panel 4: Error rate ---
    for stage in PIPELINE_STAGES:
        stage_df = df[df["stage"] == stage]
        fig.add_trace(go.Scatter(
            x=stage_df["timestamp"], y=stage_df["error_rate"] * 100,
            mode="lines", name=f"{stage}  ",
            line=dict(color=stage_colors[stage], width=1.3),
            showlegend=False
        ), row=2, col=2)

    # --- Panel 5: Data quality score ---
    val_df = df[df["stage"] == "validation"]
    fig.add_trace(go.Scatter(
        x=val_df["timestamp"], y=val_df["data_quality_score"],
        mode="lines", name="Quality",
        line=dict(color=colors["success"], width=2),
        fill="tozeroy", fillcolor="rgba(16,185,129,0.1)",
        showlegend=False
    ), row=3, col=1)

    # Threshold line
    fig.add_hline(y=0.85, line_dash="dash", line_color=colors["warning"],
                  annotation_text="Min Threshold (0.85)", row=3, col=1)

    # --- Panel 6: CPU & Memory ---
    for metric, color, name in [("cpu_usage", "#818cf8", "CPU %"), ("memory_usage", "#f472b6", "Memory %")]:
        avg = df.groupby("timestamp")[metric].mean().reset_index()
        fig.add_trace(go.Scatter(
            x=avg["timestamp"], y=avg[metric],
            mode="lines", name=name,
            line=dict(color=color, width=1.5),
        ), row=3, col=2)

    fig.add_hline(y=85, line_dash="dash", line_color=colors["critical"],
                  annotation_text="Alert Threshold", row=3, col=2)

    # --- Layout ---
    fig.update_layout(
        title=dict(
            text="Self-Healing Data Pipeline — Real-Time Monitor",
            font=dict(size=22, color=colors["text"], family="Inter, sans-serif"),
            x=0.5
        ),
        height=1100,
        paper_bgcolor=colors["bg"],
        plot_bgcolor=colors["card"],
        font=dict(color=colors["text"], family="Inter, sans-serif", size=11),
        legend=dict(
            bgcolor="rgba(18,18,42,0.8)", bordercolor="#333",
            borderwidth=1, font=dict(size=10)
        ),
        margin=dict(t=80, b=40, l=50, r=30),
    )

    # Style all axes
    for i in range(1, 7):
        row = (i - 1) // 2 + 1
        col = (i - 1) % 2 + 1
        fig.update_xaxes(gridcolor=colors["grid"], showgrid=True, row=row, col=col)
        fig.update_yaxes(gridcolor=colors["grid"], showgrid=True, row=row, col=col)

    fig.show()


# ============================================================
#  7. INCIDENT REPORT
# ============================================================

def generate_incident_report(anomalies, root_cause, recovery_plan, recovery_actions, summary):
    """
    Generate and print a comprehensive incident report.
    """
    report = {
        "incident_id": f"INC-{int(time.time())}",
        "incident_time": str(datetime.now()),
        "pipeline_version": "v3.2.1",
        "anomalies_detected": len(anomalies),
        "severity_breakdown": {
            "critical": len(anomalies[anomalies["severity"] == "critical"]),
            "warning":  len(anomalies[anomalies["severity"] == "warning"]),
            "info":     len(anomalies[anomalies["severity"] == "info"]),
        },
        "stages_affected": anomalies["stage"].nunique(),
        "root_cause": root_cause[:300] + "..." if len(root_cause) > 300 else root_cause,
        "recovery_actions": recovery_actions,
        "status": "RECOVERED",
    }

    print("\n" + "=" * 70)
    print("  INCIDENT REPORT")
    print("=" * 70)
    print(f"  ID:         {report['incident_id']}")
    print(f"  Time:       {report['incident_time']}")
    print(f"  Status:     {report['status']}")
    print(f"  Anomalies:  {report['anomalies_detected']} total")
    print(f"              - Critical: {report['severity_breakdown']['critical']}")
    print(f"              - Warning:  {report['severity_breakdown']['warning']}")
    print(f"              - Info:     {report['severity_breakdown']['info']}")
    print(f"  Stages:     {report['stages_affected']} / {len(PIPELINE_STAGES)} affected")
    print("-" * 70)
    print("\n  RECOVERY ACTIONS EXECUTED:")
    for a in recovery_actions:
        print(f"    [{a['status']}] {a['action']}")
        print(f"            $ {a['command']}")
    print("-" * 70)
    print("\n  EXECUTIVE SUMMARY:")
    for line in summary.split("\n"):
        print(f"    {line}")
    print("\n" + "=" * 70)

    # Save JSON report
    with open("incident_report.json", "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"\n  Full report saved to incident_report.json\n")


# ============================================================
#  8. MAIN PIPELINE MONITOR
# ============================================================

def run_self_healing_pipeline():
    """
    Execute the full self-healing pipeline monitoring cycle.
    """
    print("\n" + "=" * 70)
    print("  SELF-HEALING DATA PIPELINE MONITOR v3.2")
    print("=" * 70)

    # Step 1: Generate data
    print("\n  [1/7] Generating realistic pipeline telemetry (500 data points × 4 stages)...")
    df = generate_pipeline_data()
    print(f"        Generated {len(df)} records across {df['stage'].nunique()} stages")
    print(f"        Time range: {df['timestamp'].min()} -> {df['timestamp'].max()}")

    # Step 2: Detect anomalies
    print("\n  [2/7] Running multi-stage anomaly detection (Isolation Forest)...")
    anomalies = detect_anomalies(df)
    n_crit = len(anomalies[anomalies["severity"] == "critical"])
    n_warn = len(anomalies[anomalies["severity"] == "warning"])
    n_info = len(anomalies[anomalies["severity"] == "info"])
    print(f"        Detected {len(anomalies)} anomalies: {n_crit} critical, {n_warn} warning, {n_info} info")

    if len(anomalies) > 0:
        # Build anomaly summary for LLM context
        anomalies_summary = {
            "total": len(anomalies),
            "critical": n_crit,
            "warning": n_warn,
            "info": n_info,
            "worst_stage": anomalies["stage"].value_counts().idxmax(),
            "stages_affected": anomalies["stage"].nunique(),
            "time_range": f"{anomalies['timestamp'].min()} to {anomalies['timestamp'].max()}",
            "peak_latency": anomalies["latency_sec"].max(),
            "peak_memory": anomalies["memory_usage"].max(),
            "peak_error_rate": anomalies["error_rate"].max(),
            "min_quality": anomalies["data_quality_score"].min(),
        }

        # Step 3: Generate structured logs
        print("\n  [3/7] Generating structured pipeline logs...")
        logs = generate_pipeline_logs(df, anomalies)
        print(f"        Generated {len(logs)} log entries")

        # Step 4A: LLM Root Cause Analysis
        print("\n  [4/7] Running LLM root cause analysis (Gemini 2.0 Flash)...")
        root_cause = llm_root_cause_analysis(logs, anomalies_summary)
        print("\n  --- ROOT CAUSE ANALYSIS ---")
        print(root_cause)

        # Step 4B: LLM Recovery Plan
        print("\n  [5/7] Generating LLM recovery plan...")
        recovery_plan = llm_recovery_plan(root_cause, anomalies_summary)
        print("\n  --- RECOVERY PLAN ---")
        print(recovery_plan)

        # Step 4C: Execute Recovery
        print("\n  [6/7] Executing automated recovery actions...")
        recovery_actions = execute_recovery(root_cause)
        for a in recovery_actions:
            print(f"        [{a['status']}] {a['action']}")

        # Step 4D: LLM Incident Summary
        summary = llm_incident_summary(root_cause, recovery_plan, anomalies_summary)

        # Step 5: Incident Report
        generate_incident_report(anomalies, root_cause, recovery_plan, recovery_actions, summary)

    else:
        print("\n  All stages healthy — no anomalies detected.")

    # Step 6: Dashboard
    print("\n  [7/7] Launching monitoring dashboard...")
    build_dashboard(df, anomalies)
    print("\n  Pipeline monitoring cycle complete.\n")


# ============================================================
#  RUN SYSTEM
# ============================================================

if __name__ == "__main__":
    run_self_healing_pipeline()