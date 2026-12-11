# monitoring

The prediction log is implemented in `src/voiceguard/monitoring/prediction_log.py` and enabled in
`docker-compose.yml`: every `/v1/predict` request is stored in SQLite with scores, decisions, latency,
audio statistics and one embedding, without audio. The drift signals are in `src/voiceguard/drift.py`.

Planned: a `/metrics` endpoint, a Prometheus/Grafana dashboard and alerts on windows of the prediction log.
