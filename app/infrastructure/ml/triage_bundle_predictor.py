from pathlib import Path
from typing import Any, ClassVar

from app.application.triage_categories import normalize_chief_complaint_category


DISCLAIMER = (
    "This is an experimental triage-support prediction for clinician review, "
    "not an autonomous triage decision, diagnosis, or treatment recommendation."
)


class TriageBundlePredictor:
    _bundle_cache: ClassVar[dict[str, dict[str, Any]]] = {}
    _embedder_cache: ClassVar[dict[str, Any]] = {}

    def __init__(self, bundle_path: str = "triage_model_bundle.joblib"):
        self.bundle_path = bundle_path

    def predict_line(self, line: dict) -> dict:
        pd = self._import_pandas()
        line = dict(line)
        line["chief_complaint"] = normalize_chief_complaint_category(
            line.get("chief_complaint"),
        )
        df_new = pd.DataFrame([line])
        out = self.predict_dataframe(df_new)
        result = out.iloc[0].to_dict()
        return {
            "y_pred": self._to_python_scalar(result["y_pred"]),
            "prediction_set": [
                self._to_python_scalar(value) for value in result["prediction_set"]
            ],
            "set_size": int(result["set_size"]),
            "probabilities": result["probabilities"],
            "threshold": self._to_python_scalar(result["threshold"]),
            "disclaimer": DISCLAIMER,
        }

    def predict_dataframe(self, df_new: Any) -> Any:
        pd = self._import_pandas()
        np = self._import_numpy()
        bundle = self._load_bundle()

        model = bundle["model"]
        class_labels = np.asarray(bundle["class_labels"])
        threshold = bundle["threshold"]
        prehospital_features = bundle["prehospital_features"]
        text_feature = bundle["text_feature"]
        embedding_cols = bundle["embedding_cols"]

        df_new = self._clean_inference_df(df_new)
        texts = df_new[text_feature].fillna("").astype(str).tolist()
        embeddings = self._get_embedder().encode(
            texts,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        embeddings_df = pd.DataFrame(
            embeddings,
            columns=embedding_cols,
            index=df_new.index,
        )

        X_new = pd.concat([df_new[prehospital_features], embeddings_df], axis=1)
        probs = model.predict_proba(X_new)
        y_pred = model.predict(X_new)
        prediction_sets = []
        for row, prediction in zip(probs, y_pred, strict=True):
            prediction_set = list(class_labels[row >= threshold])
            if not prediction_set:
                prediction_set = [prediction]
            prediction_sets.append(prediction_set)

        out = df_new.copy()
        out["y_pred"] = y_pred
        out["prediction_set"] = [list(s) for s in prediction_sets]
        out["set_size"] = [len(s) for s in prediction_sets]
        out["probabilities"] = [
            {
                str(self._to_python_scalar(label)): float(probability)
                for label, probability in zip(class_labels, row, strict=True)
            }
            for row in probs
        ]
        out["threshold"] = threshold
        return out[
            ["y_pred", "prediction_set", "set_size", "probabilities", "threshold"]
        ]

    def get_chief_complaint_classes(self) -> list[str]:
        bundle = self._load_bundle()
        model = bundle["model"]

        try:
            preprocessor = model.named_steps["preprocessor"]
            cat_pipeline = preprocessor.named_transformers_["cat"]
            onehot = cat_pipeline.named_steps["onehot"]
            cat_columns = self._get_categorical_columns(preprocessor)
            chief_complaint_index = cat_columns.index("chief_complaint")
        except (AttributeError, KeyError, ValueError) as exc:
            raise ValueError(
                "Could not read chief_complaint classes from triage model bundle."
            ) from exc

        return [
            str(value)
            for value in onehot.categories_[chief_complaint_index]
            if str(value).strip()
        ]

    def _clean_inference_df(self, df_new: Any) -> Any:
        np = self._import_numpy()
        df_new = df_new.copy()
        bundle = self._load_bundle()
        num_raw = bundle["num_raw"]
        prehospital_features = bundle["prehospital_features"]
        text_feature = bundle["text_feature"]

        for col in prehospital_features:
            if col not in df_new.columns:
                df_new[col] = np.nan
        if text_feature not in df_new.columns:
            df_new[text_feature] = np.nan

        for col in num_raw:
            df_new[col] = self._import_pandas().to_numeric(
                df_new[col],
                errors="coerce",
            )
        df_new["sex"] = df_new["sex"].astype(str).str.strip().str.upper()
        df_new.loc[
            df_new["sex"].isin(["", "NAN", "NONE", "NULL", "NA", "N/A"]),
            "sex",
        ] = np.nan
        df_new["chief_complaint"] = df_new["chief_complaint"].astype(str).str.strip()
        df_new.loc[
            df_new["chief_complaint"].isin(
                ["", "nan", "NaN", "NAN", "None", "NONE", "NULL", "NA", "N/A"]
            ),
            "chief_complaint",
        ] = np.nan
        df_new[text_feature] = df_new[text_feature].astype(str).str.strip()
        df_new.loc[
            df_new[text_feature].isin(
                ["", "nan", "NaN", "NAN", "None", "NONE", "NULL", "NA", "N/A"]
            ),
            text_feature,
        ] = np.nan
        return df_new

    def _load_bundle(self) -> dict[str, Any]:
        resolved_path = str(Path(self.bundle_path).expanduser().resolve())
        if resolved_path in self._bundle_cache:
            return self._bundle_cache[resolved_path]

        bundle_file = Path(resolved_path)
        if not bundle_file.exists():
            raise FileNotFoundError(
                f"Triage model bundle not found at {bundle_file}. "
                "Set TRIAGE_BUNDLE_PATH to the local triage_model_bundle.joblib path."
            )

        joblib = self._import_joblib()
        try:
            bundle = joblib.load(bundle_file)
        except Exception as exc:
            raise ValueError(
                f"Could not load triage model bundle at {bundle_file}. "
                "Make sure the runtime package versions match the bundle. "
                "This bundle was built with scikit-learn 1.6.1, so install "
                "the pinned requirements before running prediction."
            ) from exc
        embedding_model_name = bundle["embedding_model_name"]
        if not embedding_model_name:
            raise ValueError(
                "Missing embedding model name. Set embedding_model_name in the "
                "bundle or embeddings meta file."
            )

        self._bundle_cache[resolved_path] = bundle
        return bundle

    def _get_categorical_columns(self, preprocessor: Any) -> list[str]:
        for name, _transformer, columns in preprocessor.transformers_:
            if name == "cat":
                return list(columns)
        raise ValueError("Categorical transformer not found in model preprocessor.")

    def _get_embedder(self) -> Any:
        bundle = self._load_bundle()
        embedding_model_name = bundle["embedding_model_name"]
        if embedding_model_name in self._embedder_cache:
            return self._embedder_cache[embedding_model_name]

        sentence_transformers = self._import_sentence_transformers()
        try:
            embedder = sentence_transformers.SentenceTransformer(
                embedding_model_name,
                local_files_only=True,
            )
        except Exception as exc:
            raise ValueError(
                f"Embedding model '{embedding_model_name}' was not found in the "
                "local SentenceTransformer/Hugging Face cache. This backend runs "
                "bundle inference offline, so cache the exact embedding model "
                "from the bundle before starting the API."
            ) from exc
        self._embedder_cache[embedding_model_name] = embedder
        return embedder

    def _to_python_scalar(self, value: Any) -> Any:
        if hasattr(value, "item"):
            return value.item()
        return value

    def _import_joblib(self) -> Any:
        import joblib

        return joblib

    def _import_numpy(self) -> Any:
        import numpy as np

        return np

    def _import_pandas(self) -> Any:
        import pandas as pd

        return pd

    def _import_sentence_transformers(self) -> Any:
        import sentence_transformers

        return sentence_transformers
