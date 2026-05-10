# API Documentation

LocalCare exposes an OpenAPI 3 schema through FastAPI.

When the server is running locally:

- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`
- OpenAPI JSON: `http://127.0.0.1:8000/openapi.json`

The checked-in OpenAPI schema is available at:

```text
docs/openapi.json
```

Regenerate it after route or schema changes:

```bash
python scripts/generate_openapi.py
```

## Main Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Check local service status. |
| `POST` | `/patients` | Create a local patient record. |
| `POST` | `/encounters` | Create an intake encounter for a patient. |
| `GET` | `/encounters/{encounter_id}` | Fetch full encounter data. |
| `POST` | `/intake/{encounter_id}/transcript` | Submit an existing symptom transcript. |
| `POST` | `/intake/{encounter_id}/audio` | Upload symptom audio for local transcription, English speech translation when needed, and intake extraction. |
| `POST` | `/intake/{encounter_id}/vitals` | Submit vitals and run rule-based red flags. |
| `POST` | `/intake/{encounter_id}/summary` | Generate clinician-review SBAR summary. |
| `POST` | `/encounters/{encounter_id}/otc-suggestions` | Retrieve local DailyMed excerpts and generate OTC suggestion drafts for clinician review. |
| `POST` | `/stt/transcribe` | Transcribe audio locally and return original plus English transcript. |
| `POST` | `/triage/category` | Classify English patient text into one allowed triage-support category. |
| `POST` | `/triage/{encounter_id}/category` | Classify an encounter using only its stored English transcript. |
| `POST` | `/triage/bundle/predict` | Run the bundled triage model on one patient record. |
| `POST` | `/triage/{encounter_id}/bundle-predict` | Run the bundled triage model for an encounter using its English transcript. |
| `POST` | `/triage/bundle/input-from-audio` | Build a bundle input line from `.wav` audio and structured fields, then run bundle prediction. |

## Audio Upload Contract

`/stt/transcribe` and `/intake/{encounter_id}/audio` accept only:

```text
multipart/form-data
file=<audio file>
```

Do not send `language` or `translation_provider` fields. The backend rejects
manual language and translation-provider selection. Faster-Whisper detects the
spoken language automatically, and for non-English speech the backend uses
Faster-Whisper `task="translate"` to generate English directly from audio.

The audio endpoints return both original and English text:

```json
{
  "original_text": "Mi gira la testa e il cuore batte forte.",
  "english_text": "I feel dizzy and my heart is beating fast.",
  "detected_language": "it",
  "language_probability": 0.99,
  "translated_to_english": true
}
```

Supported extensions:

```text
wav, mp3, m4a, webm, ogg
```

## Safety

This API does not diagnose, prioritize, or recommend treatment. Automatic speech
recognition and speech translation may be inaccurate, especially for medical
symptoms. Clinical staff must review the original transcript, English
translation, and generated intake summary.

## CORS

Local browser clients are allowed by default through:

```text
CORS_ALLOW_ORIGINS=null
CORS_ALLOW_ORIGIN_REGEX=^https?://(localhost|127\.0\.0\.1|0\.0\.0\.0|\[::1\])(:\d+)?$
```

`null` supports pages opened directly with `file://`. Restart the API after
changing CORS settings.

## Clinical Extraction

Runtime clinical extraction uses the local Ollama API when configured with:

```text
LLM_PROVIDER=ollama
CLINICAL_LLM_MODEL_NAME=medgemma:4b
OLLAMA_URL=http://127.0.0.1:11434/api/generate
```

The extractor receives only the English transcript and returns structured intake
fields. It is prompted to extract facts only and not diagnose, prioritize, or
recommend treatment. Red flags still come from deterministic domain rules, not
from the LLM.

For bundle prediction, the local LLM selects `chief_complaint` from the 28
allowed bundle classes. The backend validates that category and generates
`clinical_notes` deterministically from the matching acuity template before
prediction. If the first LLM output is not an exact allowed class, the backend
retries once with a correction prompt and rejects the request if the retry is
still invalid.

## Triage Category Classifier

The triage classifier accepts only:

```json
{
  "text": "I feel dizzy and my heart is beating fast."
}
```

It does not accept `language`, CSV inputs, command-line arguments, translator
models, or manual language selection. Encounter-based classification reads only
the stored English transcript. The classifier uses the local Ollama API with
`medgemma:4b`, validates the returned category against a fixed allow-list, maps
it to acuity, and returns a template clinical note for clinician review.

## DailyMed OTC RAG

`/encounters/{encounter_id}/otc-suggestions` builds a retrieval query from the
stored encounter data, retrieves local DailyMed excerpts, and asks the
configured local Ollama model to draft OTC suggestions for clinician review.
The endpoint uses only local documents and localhost Ollama. It does not call
cloud APIs and does not diagnose, prescribe, prioritize, or replace clinician
judgment.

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

## Bundle-Based Triage Prediction

`/triage/bundle/predict` accepts one patient record and runs the bundled model
from `triage_model_bundle.joblib`. The model uses structured prehospital
features plus SentenceTransformer embeddings of `clinical_notes`.
`chief_complaint` must be one of the 28 allowed classes defined in
`app/application/triage_categories.py`.

`/triage/{encounter_id}/bundle-predict` builds the input line from patient
demographics, vitals, the LLM-produced `chief_complaint`, and deterministic
template `clinical_notes`. The prediction returns `y_pred`, `prediction_set`,
`set_size`, `probabilities`, and the bundle `threshold`.
If the stored threshold would produce an empty prediction set, the API returns
`[y_pred]` as a conservative fallback instead of an empty set.

The backend does not train a new model and does not use Ollama, MedGemma, or any
cloud API for bundle prediction.

`/triage/bundle/input-from-audio` accepts a `.wav` file and structured
prehospital fields as multipart form data. It transcribes/translates the audio
locally, asks the local LLM for `chief_complaint`, generates `clinical_notes`
from the matching acuity template, sends the completed line into the bundle
predictor, and returns both the line and prediction result.
