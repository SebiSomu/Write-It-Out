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

### Names for the People page (optional)

```powershell
pip install spacy
python -m spacy download en_core_web_md
```

spaCy and the model are MIT-licensed. Without them the People page says what to install.
`WIO_SPACY_MODEL` picks another model (e.g. `en_core_web_trf`: similar recall on names in a
quick check, about 20× slower).

### Feeling lexicon (optional)

Download NRC VAD (non-commercial licence) and unzip it under `datasets/lexicons/nrc-vad/` (or
`datasets/lexicons/nrc_vad/`). Both are git-ignored. Without it, feeling words are stored without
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
pytest tests/test_analysis.py tests/test_people.py tests/test_weekly.py tests/test_personal.py tests/test_safety.py tests/test_safety_api.py tests/test_loops.py tests/test_needs.py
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
| `app/people.py` | names (spaCy + family words), mood comparison statistics |
| `app/safety.py` | safety check: phrase rules for self-harm language; flagged entries get no analysis |
| `app/personal.py` | personal model: ridge on mood-model outputs, prequential evaluation, when the app uses it |
| `app/weekly.py` | weekly reflection: week bounds, mood comparison (Hedges' g), prompt rule |
| `app/needs.py` | needs (experimental): per-need thresholds, the default until the writer's answers give a better one |
| `app/loops.py` | stuck loops (experimental): repeated unpleasant entries on the same thing with few cause or planning words; offers a prompt |
| `app/markers.py` | language markers (API only, not shown in the app) |
