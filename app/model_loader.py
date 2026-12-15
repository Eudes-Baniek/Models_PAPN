import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import joblib
import numpy as np
import pandas as pd
import sklearn.compose._column_transformer as _ct
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, OrdinalEncoder

# Compatibilité lors du chargement de pipelines scikit-learn 1.6.1 sous scikit-learn 1.8+
if not hasattr(_ct, "_RemainderColsList"):
    class _RemainderColsList(list):
        pass

    _ct._RemainderColsList = _RemainderColsList


def _repair_sklearn_estimators(obj: Any, seen: set[int] | None = None) -> Any:
    """Répare les attributs internes manquants entre scikit-learn 1.6.1 et 1.8.0."""
    if seen is None:
        seen = set()

    obj_id = id(obj)
    if obj_id in seen:
        return obj
    seen.add(obj_id)

    if isinstance(obj, SimpleImputer) and not hasattr(obj, "_fill_dtype"):
        if hasattr(obj, "statistics_") and obj.statistics_ is not None:
            obj._fill_dtype = np.asarray(obj.statistics_).dtype
        else:
            obj._fill_dtype = np.dtype("float64")

    if isinstance(obj, OneHotEncoder):
        if not hasattr(obj, "_drop_idx_after_grouping"):
            obj._drop_idx_after_grouping = getattr(obj, "drop_idx_", None)
        if not hasattr(obj, "infrequent_enabled_"):
            obj.infrequent_enabled_ = False

    if isinstance(obj, OrdinalEncoder):
        if not hasattr(obj, "_missing_indices_"):
            obj._missing_indices_ = {}

    if hasattr(obj, "named_steps"):
        for step in obj.named_steps.values():
            _repair_sklearn_estimators(step, seen)

    if hasattr(obj, "steps"):
        for _, step in obj.steps:
            _repair_sklearn_estimators(step, seen)

    if hasattr(obj, "transformers"):
        for item in obj.transformers:
            if len(item) >= 2:
                _repair_sklearn_estimators(item[1], seen)

    if hasattr(obj, "transformers_"):
        for item in obj.transformers_:
            if len(item) >= 2:
                _repair_sklearn_estimators(item[1], seen)

    if hasattr(obj, "transformer_list"):
        for item in obj.transformer_list:
            if len(item) >= 2:
                _repair_sklearn_estimators(item[1], seen)

    if hasattr(obj, "estimator"):
        _repair_sklearn_estimators(obj.estimator, seen)

    if hasattr(obj, "estimators_"):
        for est in obj.estimators_:
            _repair_sklearn_estimators(est, seen)

    return obj


class _PortableXGBClassifierWrapper(BaseEstimator, ClassifierMixin):
    """Enveloppe un XGBClassifier avec un Booster JSON lorsque le pickle natif est incompatible."""

    def __init__(
        self,
        booster: Optional[xgb.Booster] = None,
        classes_arr: Optional[np.ndarray] = None,
        base_estimator: Optional[xgb.XGBClassifier] = None,
    ) -> None:
        self.booster = booster
        self.classes_ = classes_arr if classes_arr is not None else np.array([0, 1])
        self.n_classes_ = len(self.classes_)
        self._estimator_type = "classifier"
        self.base_estimator = base_estimator

    def fit(self, X: Any, y: Any = None) -> "_PortableXGBClassifierWrapper":
        return self

    def _raw_booster_pred(self, X: Any) -> np.ndarray:
        if self.booster is None:
            raise RuntimeError("Aucun Booster XGBoost chargé dans _PortableXGBClassifierWrapper.")
        dmatrix = xgb.DMatrix(X, enable_categorical=True)
        return np.asarray(self.booster.predict(dmatrix))

    def predict_proba(self, X: Any) -> np.ndarray:
        raw_arr = self._raw_booster_pred(X)
        if raw_arr.ndim == 2:
            return raw_arr
        probs_1 = np.clip(raw_arr.reshape(-1, 1), 0.0, 1.0)
        probs_0 = 1.0 - probs_1
        return np.hstack([probs_0, probs_1])

    def predict(self, X: Any) -> np.ndarray:
        if self.base_estimator is not None:
            try:
                self.base_estimator._Booster = self.booster
                self.base_estimator._le = LabelEncoder().fit(self.classes_)
                return self.base_estimator.predict(X)
            except Exception:
                pass

        raw_arr = self._raw_booster_pred(X)
        if raw_arr.ndim == 2:
            indices = np.argmax(raw_arr, axis=1)
        elif raw_arr.ndim == 1 and self.n_classes_ == 2 and not np.issubdtype(raw_arr.dtype, np.integer):
            indices = (raw_arr >= 0.5).astype(int)
        else:
            indices = np.rint(raw_arr).astype(int)

        indices = np.clip(indices, 0, len(self.classes_) - 1)
        return self.classes_[indices]


class ModelRegistry:
    """Charge metadata.json et les 8 pipelines .joblib depuis Models_PAPN/artifacts/."""

    def __init__(self, base_dir: Path | None = None) -> None:
        self.base_dir = Path(base_dir) if base_dir else Path(__file__).resolve().parent.parent
        self.artifacts_dir = self.base_dir / "artifacts"
        self.models_dir = self.artifacts_dir / "models"
        self.metadata_path = self.artifacts_dir / "metadata.json"

        self.metadata: Dict[str, Any] = {}
        self.models_meta: Dict[str, Dict[str, Any]] = {}
        self.pipelines: Dict[str, Any] = {}

    def _resolve_model_path(self, model_info: Dict[str, Any]) -> Path:
        artifact_file = model_info.get("artifact_file")
        if artifact_file:
            candidate_models_dir = self.models_dir / artifact_file
            if candidate_models_dir.exists():
                return candidate_models_dir

        artifact_path = model_info.get("artifact_path", "")
        candidate_meta_path = self.base_dir / artifact_path
        if candidate_meta_path.exists():
            return candidate_meta_path

        raise FileNotFoundError(
            f"Fichier modèle introuvable pour '{model_info.get('target')}' "
            f"(cherché dans {self.models_dir} et {candidate_meta_path})"
        )

    def _resolve_booster_json_path(self, model_key: str) -> Optional[Path]:
        candidates = [
            self.models_dir / f"xgb_{model_key}.json",
            self.artifacts_dir / f"xgb_{model_key}.json",
        ]
        if model_key == "nb_remorqueurs_entree":
            candidates.extend([
                self.models_dir / "xgb_remorqueurs_entree.json",
                self.artifacts_dir / "xgb_remorqueurs_entree.json",
            ])

        for path in candidates:
            if path.exists():
                return path
        return None

    def _load_joblib_skipping_corrupt_booster(self, model_path: Path) -> Any:
        """
        Charge le .joblib en contournant Booster.__setstate__ lorsque le buffer
        XGBoost sérialisé inter-plateforme provoque 'input stream corrupted'.
        """
        orig_booster_setstate = xgb.core.Booster.__setstate__

        def _noop_booster_setstate(self_booster: Any, state: Any) -> None:
            xgb.core.Booster.__init__(self_booster)

        xgb.core.Booster.__setstate__ = _noop_booster_setstate  # type: ignore[method-assign]
        try:
            return joblib.load(model_path)
        finally:
            xgb.core.Booster.__setstate__ = orig_booster_setstate  # type: ignore[method-assign]

    def _build_xgb_classifier_from_json(
        self,
        booster_json_path: Path,
        info: Dict[str, Any],
        existing_clf: Optional[xgb.XGBClassifier] = None,
    ) -> Any:
        booster = xgb.Booster()
        booster.load_model(str(booster_json_path))

        classes_meta = info.get("classes")
        if classes_meta is not None and len(classes_meta) > 0:
            classes_arr = np.asarray(classes_meta)
        else:
            n_out = int(booster.attr("num_class") or 0)
            classes_arr = np.arange(max(2, n_out))

        if existing_clf is not None:
            try:
                existing_clf._Booster = booster
                existing_clf._le = LabelEncoder().fit(classes_arr)
                existing_clf.n_classes_ = len(classes_arr)
                existing_clf._estimator_type = "classifier"
                n_features = booster.num_features()
                if n_features and n_features > 0:
                    existing_clf.n_features_in_ = n_features
                return existing_clf
            except Exception:
                pass

        return _PortableXGBClassifierWrapper(
            booster=booster,
            classes_arr=classes_arr,
            base_estimator=existing_clf,
        )

    def _attach_booster_to_pipeline(
        self,
        pipeline: Any,
        booster_json_path: Path,
        info: Dict[str, Any],
    ) -> Any:
        if isinstance(pipeline, Pipeline):
            steps = []
            replaced = False
            for name, step in pipeline.steps:
                if isinstance(step, xgb.XGBClassifier):
                    clf = self._build_xgb_classifier_from_json(
                        booster_json_path, info, existing_clf=step
                    )
                    steps.append((name, clf))
                    replaced = True
                else:
                    steps.append((name, step))
            if replaced:
                return Pipeline(steps)

        if isinstance(pipeline, xgb.XGBClassifier):
            return self._build_xgb_classifier_from_json(
                booster_json_path, info, existing_clf=pipeline
            )

        return pipeline

    def load_all(self) -> None:
        if not self.metadata_path.exists():
            raise FileNotFoundError(f"metadata.json introuvable : {self.metadata_path}")

        with open(self.metadata_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        self.models_meta = self.metadata.get("models", {})
        self.pipelines.clear()

        for model_key, info in self.models_meta.items():
            model_path = self._resolve_model_path(info)
            booster_json_path = self._resolve_booster_json_path(model_key)

            try:
                pipeline = joblib.load(model_path)
            except Exception as exc:
                if booster_json_path is not None:
                    pipeline = self._load_joblib_skipping_corrupt_booster(model_path)
                else:
                    raise RuntimeError(
                        f"Échec du chargement de '{model_key}' ({model_path.name}) "
                        f"et aucun booster JSON de secours trouvé : {exc}"
                    ) from exc

            _repair_sklearn_estimators(pipeline)

            if booster_json_path is not None:
                pipeline = self._attach_booster_to_pipeline(
                    pipeline, booster_json_path, info
                )

            self.pipelines[model_key] = pipeline

    def list_models(self) -> Dict[str, Dict[str, Any]]:
        summary: Dict[str, Dict[str, Any]] = {}
        for key, info in self.models_meta.items():
            summary[key] = {
                "target": info.get("target"),
                "task": info.get("task"),
                "estimator": info.get("estimator"),
                "features": info.get("features", []),
                "classes": info.get("classes"),
            }
        return summary

    def predict(self, model_key: str, input_features: Dict[str, Any]) -> Tuple[Any, Dict[str, Any]]:
        if model_key not in self.pipelines:
            available = ", ".join(self.pipelines.keys())
            raise KeyError(f"Modèle '{model_key}' inconnu. Cibles disponibles : {available}")

        info = self.models_meta[model_key]
        pipeline = self.pipelines[model_key]
        _repair_sklearn_estimators(pipeline)

        expected_features = info.get("features", [])
        task = info.get("task")

        row = {col: input_features.get(col, None) for col in expected_features}
        df_input = pd.DataFrame([row], columns=expected_features)

        raw_pred = pipeline.predict(df_input)[0]

        if task == "classification":
            classes = info.get("classes")
            if classes is not None and len(classes) > 0:
                if isinstance(raw_pred, (str, bytes)) and raw_pred in classes:
                    pred_value = raw_pred
                else:
                    try:
                        idx = int(float(raw_pred))
                        if 0 <= idx < len(classes):
                            pred_value = classes[idx]
                        elif raw_pred in classes:
                            pred_value = raw_pred
                        else:
                            pred_value = idx
                    except (ValueError, TypeError):
                        pred_value = raw_pred
            else:
                pred_value = int(raw_pred) if np.issubdtype(type(raw_pred), np.integer) else raw_pred
        else:
            pred_value = round(float(raw_pred), 4)

        return pred_value, info


registry = ModelRegistry()