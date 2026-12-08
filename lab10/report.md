# Lab 10 — Prediction Service, Load, and Drift

**Author:** Khalid Chalabi · **Student ID:** 73716
**Model:** Lab 08 distilled FP32 `KhalidStudentCNN` (88.46% test accuracy)

## Service behavior

The FastAPI application loads the model once during startup. `GET /health` reports readiness; `POST /predict` accepts a normalized 28 × 28 image and returns a class prediction with probabilities. Invalid shapes, non-finite values, and pixels outside `[0, 1]` receive clear 400 responses. Accepted requests are recorded as JSONL with a timestamp, SHA-256 input hash, prediction, confidence, latency, and input mean.

## Validation

The six API and drift-monitor tests passed with `python -m pytest lab10/tests -v -s`. They cover tensor preprocessing, service health, prediction probabilities, invalid input handling, a first-1,000-image regression check, request logging, and drift-alert behavior. The regression floor is 86.46%, two percentage points below the Lab 08 deployment accuracy of 88.46%.

## Local load matrix

Locust ran each concurrency level for five seconds against the local service. All **2,935 requests** completed without failures.

| Concurrent users | Requests | Failures | p50 (ms) | p95 (ms) | p99 (ms) | Requests/s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 98 | 0 | 7 | 9 | 45 | 23.28 |
| 10 | 798 | 0 | 19 | 38 | 96 | 173.49 |
| 50 | 1,021 | 0 | 190 | 250 | 400 | 220.62 |
| 100 | 1,018 | 0 | 390 | 680 | 1,700 | 216.96 |

Tail latency rose sharply at 100 users. These short measurements describe one local CPU and are not a production capacity estimate.

## Drift check

The monitor compares request-level image means with a reference built from 5,000 Fashion-MNIST training images. An 80-image brightness-shift run produced a KS p-value of `7.46 × 10⁻³⁴` and PSI of `1.788`, crossing both configured alert thresholds. The example policy calls for retraining review after alerts persist for three consecutive days or measured accuracy drops by more than 5%.

Image brightness is a narrow drift signal; production monitoring should include richer input features and labeled outcomes. Model versioning, rollback, and request-log retention also remain local-file concerns in this exercise.

## Evidence

- `results/reference_input_means.json` — 5,000-image reference distribution
- `results/drift_demo.json` — shifted-input drift metrics
- `results/locust/load_summary.json` and `results/locust/*.csv` — load matrix summaries and raw Locust output
- `logs/requests.jsonl` and `logs/drift_alerts.jsonl` — request and alert records
