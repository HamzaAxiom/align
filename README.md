# Align

Local, real-time AI posture monitoring using MediaPipe BlazePose, geometric feature extraction, LightGBM, and temporal intelligence.

## Structure

- `backend/` — Python inference engine, FastAPI server, and SQLite storage
- `training/` — Dataset preparation, experiments, and LightGBM training
- `frontend/` — Flutter desktop/mobile app
- `tests/` — Unit tests

## Setup (Backend Engine)

```bash
pip install -r backend/requirements.txt
```

Run tests:

```bash
python -m unittest discover -s tests
```

Run pose benchmark:

```bash
python training/experiments/benchmark_pose.py --source 0
```
