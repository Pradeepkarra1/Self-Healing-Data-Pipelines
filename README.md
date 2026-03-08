# Self-Healing Data Pipelines

An AI-powered, self-healing data pipeline monitoring system that uses **anomaly detection** (Isolation Forest) and **Google Gemini LLM** to automatically detect failures, diagnose root causes, generate recovery plans, and execute remediation actions.

## Features

- **Realistic Pipeline Simulation** — 2,000 telemetry records across 4 pipeline stages (ingestion, transformation, validation, loading) with business-hour load patterns and cascading failure injection
- **Multi-Stage Anomaly Detection** — Per-stage Isolation Forest with severity scoring (critical/warning/info)
- **AI-Powered Diagnosis** — 3-stage Gemini LLM integration:
  - Root cause analysis from logs + metrics
  - Multi-step recovery plan generation
  - Executive post-incident summary
- **Automated Recovery Engine** — Simulates executing recovery commands (Spark restart, Kafka rebalance, DB pool expansion, etc.)
- **Real-Time Dashboard** — 6-panel dark-themed Plotly dashboard with latency trends, anomaly maps, throughput, error rates, data quality, and resource utilization
- **Incident Reporting** — Structured console output + JSON export

## Tech Stack

| Technology | Purpose |
|-----------|---------|
| Python | Core language |
| scikit-learn | Isolation Forest anomaly detection |
| Google Gemini API | LLM-based root cause analysis & recovery planning |
| Plotly | Interactive visualization dashboard |
| Pandas / NumPy | Data generation & manipulation |

## Setup

### 1. Install Dependencies

```bash
pip install pandas numpy scikit-learn google-genai plotly
```

### 2. Set Your Google API Key

```bash
# Option A: Environment variable (recommended)
export GOOGLE_API_KEY="your-api-key-here"

# Option B: Edit the script directly
# Update the api_key parameter in the CONFIG section
```

Get a free API key at [Google AI Studio](https://aistudio.google.com/apikey)

### 3. Run

```bash
python Self_Healing_Data_Pipelines.py
```

## Output

The system will:
1. Generate realistic 24-hour pipeline telemetry data
2. Detect anomalies across all pipeline stages
3. Generate structured logs from anomaly events
4. Run LLM root cause analysis (with graceful fallback)
5. Generate a multi-step recovery plan
6. Execute automated recovery actions
7. Produce an incident report (console + JSON)
8. Launch an interactive Plotly monitoring dashboard

## Dashboard Preview

The 6-panel dashboard includes:
- Pipeline latency by stage with anomaly markers
- Anomaly detection map (CPU vs Memory, colored by severity)
- Throughput over time
- Error rate trends
- Data quality score with threshold line
- Resource utilization (CPU & Memory)

## License

MIT
