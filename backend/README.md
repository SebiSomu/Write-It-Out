# Backend

FastAPI + SQLCipher. Each account has its own encrypted database under `backend/data/`
(git-ignored). Nothing leaves the machine.

All commands are PowerShell, from `C:\write-it-out\backend` unless stated.

## Set up (once)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

`requirements.txt` installs FastAPI, uvicorn, argon2-cffi and sqlcipher3.
If PowerShell blocks `Activate.ps1`: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

### Mood and emotion models (optional)

The backend runs without them. Entry analysis then reports `available: false` with the reason.
To enable it, install torch and the ML package into this same environment:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ..\ml
python -c "import torch, writeitout_ml; print('ok')"
```

Train the models first (see `ml/README.md`). The newest `ml/checkpoints/mood-*` and
`emotions-*` are used, or set `WIO_MOOD_MODEL` / `WIO_EMOTIONS_MODEL` to a checkpoint folder.

### Feeling lexicon (optional)

Download NRC VAD (non-commercial licence) and unzip it under `datasets/nrc_vad/` or
`datasets/nrc-vad/`. Both are git-ignored. Without it, feeling words are stored without
a position.

## Run

```powershell
.venv\Scripts\Activate.ps1
uvicorn app.main:app --reload --port 8000
```

Start it from `backend\`, since `app.main` is resolved relative to the current folder.
Drop `--reload` for long analysis runs: a reload unloads the model.
The frontend (`npm run dev` in `frontend\`) proxies `/api` to port 8000.

## Test

```powershell
pip install pytest
pytest tests/test_analysis.py
python tests/test_markers.py
python tests/test_vocabulary.py
```

## Where things are

| File | What |
|---|---|
| `app/main.py` | API routes |
| `app/vault.py`, `app/db.py` | accounts, key derivation (Argon2id), encrypted storage |
| `app/feelings.py`, `app/vocabulary.py` | feeling words, vocabulary stats |
| `app/analysis.py` | model analysis, cached per entry |
| `app/markers.py` | language markers (API only, not shown in the app) |
