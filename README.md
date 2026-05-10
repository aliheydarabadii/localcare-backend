# LocalCare Intake Copilot Backend

LocalCare Intake Copilot is a fully local clinical intake assistant backend. It
collects patient information, stores spoken symptom transcripts, extracts
structured intake fields with a local Ollama model adapter, evaluates
deterministic red-flag rules, and generates a doctor-ready SBAR summary.

The backend is intentionally local-first. It does not call cloud AI APIs,
OpenAI, Google, Azure, or any external hosted model service.

## Safety Disclaimer

This system does not diagnose, recommend treatment, or replace clinicians. It is
only an intake support tool for collecting information, highlighting deterministic
rule-based red flags, and preparing a summary for licensed clinical review.

Automatic speech recognition and speech translation may be inaccurate,
especially for medical symptoms. The original transcript, English translation,
and generated summary must be reviewed by clinical staff. This system does not
diagnose, prioritize, or recommend treatment.

Every generated SBAR summary includes:

> This is an intake summary, not a diagnosis. A licensed clinician must review
> the information.

## Run Locally

```bash
cd localcare-backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

Interactive API documentation is available at:

```text
http://127.0.0.1:8000/docs
http://127.0.0.1:8000/redoc
```

## Run With Docker

Build the image from the backend directory:

```bash
cd localcare-backend
docker build -t localcare-backend .
```

Create an environment file if you do not already have one:

```bash
cp .env.example .env
```

Run the API:

```bash
docker run --rm \
  -p 8000:8000 \
  --env-file .env \
  -e OLLAMA_URL=http://host.docker.internal:11434/api/generate \
  -e LOCALCARE_DATABASE_URL=sqlite:////data/localcare.db \
  -v localcare-data:/data \
  -v localcare-hf:/home/appuser/.cache/huggingface \
  localcare-backend
```

On Docker Desktop for macOS, `host.docker.internal` lets the container reach
Ollama running on your Mac. On Linux, add
`--add-host=host.docker.internal:host-gateway` to the `docker run` command.
Docker Desktop for macOS does not expose the Mac MPS GPU to Linux containers, so
this Dockerfile defaults Faster-Whisper to CPU with `int8` compute.

The image includes `triage_model_bundle.joblib` from the project root and stores
SQLite data in the `localcare-data` Docker volume. Faster-Whisper and
SentenceTransformer files are cached in the `localcare-hf` volume after first
use. For fully offline runs, make sure those model files are already present in
that cache volume or mount a prepared Hugging Face cache.

## Create The Database

The SQLite database is created automatically on application startup. By default,
it uses:

```text
sqlite:///./localcare.db
```

To configure it locally:

```bash
cp .env.example .env
```

Then edit `LOCALCARE_DATABASE_URL` if needed.

The `.env.example` local settings are:

```text
LOCALCARE_MODE=local
LOCALCARE_DATABASE_URL=sqlite:///./localcare.db
LOCALCARE_LOG_LEVEL=INFO
CORS_ALLOW_ORIGINS=null
CORS_ALLOW_ORIGIN_REGEX=^https?://(localhost|127\.0\.0\.1|0\.0\.0\.0|\[::1\])(:\d+)?$
STT_PROVIDER=faster_whisper
FASTER_WHISPER_MODEL=large-v3
FASTER_WHISPER_DEVICE=cpu
FASTER_WHISPER_COMPUTE_TYPE=int8
FASTER_WHISPER_VAD_FILTER=true
FASTER_WHISPER_BEAM_SIZE=5
FORCE_ENGLISH_TRANSLATION_FOR_NON_ENGLISH=true
LLM_PROVIDER=ollama
CLINICAL_LLM_MODEL_NAME=medgemma:4b
TRIAGE_MODEL_NAME=medgemma:4b
OTC_LLM_MODEL_NAME=medgemma:4b
OLLAMA_URL=http://127.0.0.1:11434/api/generate
TRIAGE_BUNDLE_PATH=./triage_model_bundle.joblib
DAILYMED_DOCS_PATH=./data/dailymed/otc
DAILYMED_INDEX_PATH=./data/dailymed_index.joblib
DAILYMED_EMBEDDING_MODEL_NAME=all-MiniLM-L6-v2
DAILYMED_TOP_K=6
DAILYMED_MAX_CHARS=1400
DAILYMED_LOCAL_FILES_ONLY=true
SAVE_AUDIO_FILES=false
MAX_AUDIO_UPLOAD_MB=25
```

DailyMed OTC RAG setup:

- Place DailyMed SPL ZIP/XML, text, JSON, or CSV files under `./data/dailymed/otc` or set `DAILYMED_DOCS_PATH`.
- The first OTC request builds a local index at `DAILYMED_INDEX_PATH`.
- If the embedding model is not cached, set `DAILYMED_LOCAL_FILES_ONLY=false` once while online, then set it back to `true` for offline use.

## Example Intake Flow

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Create a patient:

```bash
curl -X POST http://127.0.0.1:8000/patients \
  -H "Content-Type: application/json" \
  -d '{
    "full_name": "Demo Patient",
    "age": 72,
    "sex": "female"
  }'
```

Create an encounter. Replace `PATIENT_ID` with the returned patient id:

```bash
curl -X POST http://127.0.0.1:8000/encounters \
  -H "Content-Type: application/json" \
  -d '{
    "patient_id": "PATIENT_ID",
    "reason": "spoken symptom intake"
  }'
```

Submit a transcript. Replace `ENCOUNTER_ID` with the returned encounter id:

```bash
curl -X POST http://127.0.0.1:8000/intake/ENCOUNTER_ID/transcript \
  -H "Content-Type: application/json" \
  -d '{
    "transcript": "I feel dizzy and my heart is beating fast since this morning. I also feel short of breath."
  }'
```

Or upload audio and let the local Faster-Whisper model detect the spoken
language and produce English text automatically:

```bash
curl -X POST "http://localhost:8000/intake/ENCOUNTER_ID/audio" \
  -F "file=@patient_audio.wav"
```

Submit vitals:

```bash
curl -X POST http://127.0.0.1:8000/intake/ENCOUNTER_ID/vitals \
  -H "Content-Type: application/json" \
  -d '{
    "blood_pressure_systolic": 150,
    "blood_pressure_diastolic": 95,
    "heart_rate": 118,
    "spo2": 94,
    "temperature_c": 37.9
  }'
```

Generate the SBAR summary:

```bash
curl -X POST http://127.0.0.1:8000/intake/ENCOUNTER_ID/summary
```

Fetch the full encounter:

```bash
curl http://127.0.0.1:8000/encounters/ENCOUNTER_ID
```

Generate OTC suggestions using DailyMed RAG:

```bash
curl -X POST http://127.0.0.1:8000/encounters/ENCOUNTER_ID/otc-suggestions
```

Classify English text into an experimental triage-support category:

```bash
curl -X POST http://127.0.0.1:8000/triage/category \
  -H "Content-Type: application/json" \
  -d '{
    "text": "I feel dizzy and my heart is beating fast."
  }'
```

Classify the stored English transcript for an encounter:

```bash
curl -X POST http://127.0.0.1:8000/triage/ENCOUNTER_ID/category
```

Run the bundled triage prediction model on one patient record:

```bash
curl -X POST http://127.0.0.1:8000/triage/bundle/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 72,
    "sex": "F",
    "chief_complaint": "Severe shortness of breath",
    "systolic_bp": 150,
    "diastolic_bp": 95,
    "heart_rate": 118,
    "respiratory_rate": 24,
    "temperature": 37.9,
    "spo2": 94,
    "pain_score": 6,
    "clinical_notes": "Patient c/o Severe shortness of breath. Patient in moderate distress. Rapid assessment indicates emergent condition. Vital signs concerning."
  }'
```

Run the bundled triage prediction model for an encounter:

```bash
curl -X POST http://127.0.0.1:8000/triage/ENCOUNTER_ID/bundle-predict
```

Run the bundle model from a `.wav` voice file plus structured fields:

```bash
curl -X POST http://127.0.0.1:8000/triage/bundle/input-from-audio \
  -F "file=@voice.wav" \
  -F "age=72" \
  -F "sex=F" \
  -F "systolic_bp=150" \
  -F "diastolic_bp=95" \
  -F "heart_rate=118" \
  -F "respiratory_rate=24" \
  -F "temperature=37.9" \
  -F "spo2=94" \
  -F "pain_score=6"
```

The response includes the exact completed line sent to the bundle model plus the
prediction output:

```json
{
  "line": {
    "age": 72,
    "sex": "F",
    "chief_complaint": "Severe shortness of breath",
    "systolic_bp": 150,
    "diastolic_bp": 95,
    "heart_rate": 118,
    "respiratory_rate": 24,
    "temperature": 37.9,
    "spo2": 94,
    "pain_score": 6,
    "clinical_notes": "Patient c/o Severe shortness of breath. Patient in moderate distress. Rapid assessment indicates emergent condition. Vital signs concerning."
  },
  "y_pred": 2,
  "prediction_set": [2, 3],
  "set_size": 2,
  "probabilities": {
    "1": 0.03,
    "2": 0.62,
    "3": 0.31,
    "4": 0.04,
    "5": 0.0
  },
  "threshold": 0.25,
  "disclaimer": "This is an experimental triage-support prediction for clinician review, not an autonomous triage decision, diagnosis, or treatment recommendation."
}
```

## Low-Memory Speech Translation To English

The system uses Faster-Whisper for both original-language transcription and
English speech translation. The patient does not select a language manually.
`/stt/transcribe` and `/intake/{encounter_id}/audio` accept only a multipart
audio `file` field. Manual `language` and translation-provider fields are
rejected.

Faster-Whisper detects the spoken language automatically. For English speech,
the original transcript is used as the English transcript. For non-English
speech, the backend runs Faster-Whisper again with `task="translate"` to produce
English text directly from the audio.

No separate text translation model is loaded. The backend does not use NLLB,
OPUS-MT, Google Translate, `deep_translator`, or any online translation service.
This keeps memory use lower than loading a second translation model.

Both the original transcript and English transcript are stored. Clinical
extraction, deterministic red-flag rules, and SBAR summaries use the English
transcript.

Uploaded audio is written to a temporary file for local processing and deleted
after processing by default. Set `SAVE_AUDIO_FILES=true` only when local
debugging requires retaining uploaded audio.

Clinical staff must review the original transcript, English translation, and
generated summary because speech recognition and translation can be wrong.

Direct transcription example:

```bash
curl -X POST "http://localhost:8000/stt/transcribe" \
  -F "file=@patient_audio.wav"
```

## API Documentation

FastAPI serves the OpenAPI schema at:

```text
http://127.0.0.1:8000/openapi.json
```

The project also includes checked-in API documentation:

- `docs/API.md`
- `docs/openapi.json`

Regenerate the OpenAPI schema after route or schema changes:

```bash
python scripts/generate_openapi.py
```

## Triage Category Classifier

The triage category classifier accepts only English text:

```python
classify_text(text: str) -> dict
```

It does not accept language, CSV files, command-line arguments, translator
models, or manual language selection. The backend already produces an English
transcript through Faster-Whisper, so `/triage/{encounter_id}/category` reads
only the stored `english_transcript_text`.

The classifier calls the local Ollama API with `medgemma:4b` and requires the
model to return JSON containing one allowed category. The returned category is
normalized, validated against the fixed allow-list, mapped to acuity, and used
to generate a template clinical note.

This is experimental triage support for clinician review. It is not an
autonomous triage decision, diagnosis, or treatment recommendation.

## Ollama Clinical Extraction

Clinical extraction is configured through:

```text
LLM_PROVIDER=ollama
CLINICAL_LLM_MODEL_NAME=medgemma:4b
OLLAMA_URL=http://127.0.0.1:11434/api/generate
```

The Ollama extractor receives only the English transcript and returns structured
intake fields: chief complaint, symptoms, onset, severity, medications,
allergies, and missing questions. For bundle prediction, Ollama selects only
`chief_complaint` from the 28 allowed bundle classes. The backend validates that
category exactly. If Ollama returns a non-class label such as `Sore throat`, the
backend retries once with a correction prompt that requires an exact allowed
class such as `Cold symptoms`; if the retry is still invalid, the request is
rejected. The backend then generates `clinical_notes` deterministically from the
acuity template used by the category. The prompt explicitly instructs the model
to extract facts only and not diagnose, prioritize, or recommend treatment.
Deterministic red flags still come only from `app/domain/rules.py`.

For automated tests or demos without Ollama, set:

```text
LLM_PROVIDER=mock
```

## Local DailyMed RAG For OTC Suggestions

LocalCare includes an optional retrieval-augmented generation path for
clinician-review OTC suggestions. It is local-first: DailyMed documents are read
from disk, embeddings are created locally, the retrieval index is stored locally,
and the generation step calls only the configured local Ollama endpoint.

The RAG flow is:

```text
encounter data
  -> patient + clinical extraction + vitals + English transcript
  -> retrieval query
  -> local DailyMed document index
  -> top DailyMed excerpts
  -> local Ollama OTC prompt
  -> OTC suggestion draft with source titles and disclaimer
```

Endpoint:

```bash
curl -X POST http://127.0.0.1:8000/encounters/ENCOUNTER_ID/otc-suggestions
```

Configuration:

```text
OTC_LLM_MODEL_NAME=medgemma:4b
DAILYMED_DOCS_PATH=./data/dailymed/otc
DAILYMED_INDEX_PATH=./data/dailymed_index.joblib
DAILYMED_EMBEDDING_MODEL_NAME=all-MiniLM-L6-v2
DAILYMED_TOP_K=6
DAILYMED_MAX_CHARS=1400
DAILYMED_LOCAL_FILES_ONLY=true
```

Supported local document inputs include DailyMed SPL ZIP/XML files, plain text,
JSON, and CSV records. The first request builds `DAILYMED_INDEX_PATH`; later
requests reuse that local index unless it is deleted. If
`DAILYMED_LOCAL_FILES_ONLY=true`, the embedding model must already be cached
locally.

Safety boundaries:

- The RAG tool uses only retrieved DailyMed excerpts for OTC suggestions.
- It does not diagnose, prioritize, prescribe, or recommend treatment.
- If the excerpts do not clearly support an OTC option, the model is instructed
  to return an empty suggestion list.
- Every response includes the OTC disclaimer and must be reviewed by clinical
  staff.

## Bundle-Based Triage Prediction

The bundle predictor loads the final model from `triage_model_bundle.joblib`.
The path is configured with:

```text
TRIAGE_BUNDLE_PATH=./triage_model_bundle.joblib
```

The bundle contains the trained model, class labels, conformal threshold,
structured prehospital feature list, text feature name, raw numeric feature
list, embedding column names, and `embedding_model_name`. The backend does not
train a new model and does not call Ollama or MedGemma for this prediction.
The bundled model was serialized with `scikit-learn==1.6.1`, so the project
requirements pin that version for reliable local inference.

Inference uses structured prehospital features plus SentenceTransformer
embeddings of `clinical_notes`. `chief_complaint` must be exactly one of the 28
allowed bundle classes defined in `app/application/triage_categories.py`.

Because bundle inference is offline, the exact SentenceTransformer model named
inside the bundle must already exist in the local Hugging Face cache. If the
bundle uses `sentence-transformers/all-MiniLM-L6-v2`, cache it once while online:

```bash
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
```

`/triage/bundle/input-from-audio` creates that same input line directly from a
`.wav` voice file and structured fields. It asks the local LLM for
`chief_complaint`, generates `clinical_notes` from the matching acuity template,
sends the completed line into the bundle model, and returns both the line and
prediction result.

The model returns a point prediction and a prediction set. The prediction set is
built with the `threshold` stored in the bundle. If that threshold would return
an empty set, the API falls back to `[y_pred]` so the response is still usable
for clinician review. The output is decision support only and must be reviewed
by clinical staff.

## Architecture

The backend follows a clean architecture / hexagonal structure:

- `app/domain`: domain models and deterministic medical red-flag rules.
- `app/application`: service orchestration and ports for model/runtime/storage
  dependencies.
- `app/infrastructure`: SQLite repository, Faster-Whisper STT, mock STT,
  Ollama/mock LLM extraction, DailyMed retrieval, bundle prediction, and export
  adapters.
- `app/api`: FastAPI route handlers and request/response schemas.

FastAPI handlers are thin. Business workflow logic lives in application
services. Red-flag logic lives in `app/domain/rules.py`. Database code stays in
`app/infrastructure/db`. Domain models do not know about FastAPI, SQLAlchemy, or
external runtimes.

## Local Model Adapters

The Ollama clinical extractor is the runtime adapter for structured intake
extraction. The mock LLM extractor remains available for automated tests and
offline demos. It uses keyword matching only and can identify dizziness,
palpitations, shortness of breath, chest pain, fever, bleeding, fainting or loss
of consciousness, fall injury, and back injury.

Faster-Whisper is the primary STT adapter and is loaded lazily so the model is
not created until an audio processing request. The default model is `large-v3`
on CUDA with FP16 compute. After transcription and any English speech
translation finish, the adapter releases the model reference, runs Python garbage
collection, and clears CUDA cache when PyTorch CUDA is available so another local
model can be loaded.

The mock STT adapter is used in automated tests and returns a deterministic
Italian original transcript, English translation, detected language metadata,
and Faster-Whisper provider metadata. Tests do not load the real Faster-Whisper
model.

For macOS or Docker CPU runs, keep `.env` aligned with `.env.example`:

```text
FASTER_WHISPER_DEVICE=cpu
FASTER_WHISPER_COMPUTE_TYPE=int8
```

Use CUDA settings only on a machine with a CUDA-enabled CTranslate2/
Faster-Whisper install:

```text
FASTER_WHISPER_DEVICE=cuda
FASTER_WHISPER_COMPUTE_TYPE=float16
```

## Tests

```bash
pytest
```

The test suite covers red-flag detection, transcript extraction, STT upload
validation, low-memory speech translation through the mock STT adapter, English
clinical extraction/red-flag behavior, and a full API intake flow with
transcript, vitals, summary generation, and encounter retrieval.

## Roadmap

1. Improve Faster-Whisper model management and local audio preprocessing.
2. Add image attachment support.
3. Add benchmark endpoint for RAM, latency, and tokens per second.
4. Add PDF export alongside the existing Markdown summary exporter.
5. Add a React doctor dashboard.
