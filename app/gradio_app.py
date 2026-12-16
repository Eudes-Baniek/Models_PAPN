import json
import os
import traceback
from typing import Any, Dict, List

import gradio as gr
import numpy as np

from app.model_loader import registry

if not registry.pipelines:
    registry.load_all()

DEFAULT_PORT_FEATURES: Dict[str, Any] = {
    "Longueur": 185,
    "Largeur": 28,
    "Tirant_eau": 10.2,
    "Tonnage": 24500,
    "precipitation": 2,
    "vitesse_vent": 7.5,
    "rafales_vent": 23,
    "temperature": 25,
    "nb_heure_manoeuvre_entree": 1.5,
    "nb_heure_manoeuvre_sortie": 2,
    "Duree_préparation": 7,
    "Mois": 12,
    "Jour_semaine": 15,
    "Type": "BULK CARRIER",
    "Type_cargo": "Vrac solide",
    "Marchandise": "Blé",
    "Mouvement": "Déchargement",
    "Client": "SOCOTRANS",
}

NUMERIC_KEYS: List[str] = [
    "Longueur",
    "Largeur",
    "Tirant_eau",
    "Tonnage",
    "precipitation",
    "vitesse_vent",
    "rafales_vent",
    "temperature",
    "nb_heure_manoeuvre_entree",
    "nb_heure_manoeuvre_sortie",
    "Duree_préparation",
    "Mois",
    "Jour_semaine",
]

CATEGORICAL_KEYS: List[str] = [
    "Type",
    "Type_cargo",
    "Marchandise",
    "Mouvement",
    "Client",
]

ALL_DEDICATED_KEYS: List[str] = NUMERIC_KEYS + CATEGORICAL_KEYS


def _resolve_gradio_auth() -> tuple[str, str] | None:
    app_user = os.getenv("APP_USER", "").strip()
    app_password = os.getenv("APP_PASSWORD", "").strip()
    if app_user and app_password:
        return (app_user, app_password)
    return None


def _to_json_safe(val: Any) -> Any:
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating,)):
        return float(val)
    if isinstance(val, np.ndarray):
        return val.tolist()
    return val


def _to_number_or_none(val: Any) -> float | int | None:
    if val is None or val == "":
        return None
    try:
        f_val = float(val)
        if np.isnan(f_val):
            return None
        return int(f_val) if f_val.is_integer() else f_val
    except (ValueError, TypeError):
        return None


def _to_str_or_none(val: Any) -> str | None:
    if val is None:
        return None
    s_val = str(val).strip()
    return s_val if s_val != "" else None


def _model_choices() -> list[str]:
    return list(registry.models_meta.keys())


def _build_features_from_form(*form_values: Any) -> Dict[str, Any]:
    features: Dict[str, Any] = {}
    for idx, key in enumerate(ALL_DEDICATED_KEYS):
        raw_val = form_values[idx] if idx < len(form_values) else None
        if key in NUMERIC_KEYS:
            features[key] = _to_number_or_none(raw_val)
        else:
            features[key] = _to_str_or_none(raw_val)
    return features


def _render_feature_form(prefix: str, inputs_map: Dict[str, gr.Component]) -> List[gr.Component]:
    gr.Markdown("### Variables numériques")
    with gr.Row():
        for col in NUMERIC_KEYS[:5]:
            inputs_map[col] = gr.Number(
                value=DEFAULT_PORT_FEATURES.get(col),
                label=col,
                elem_id=f"{prefix}_{col}",
            )
    with gr.Row():
        for col in NUMERIC_KEYS[5:10]:
            inputs_map[col] = gr.Number(
                value=DEFAULT_PORT_FEATURES.get(col),
                label=col,
                elem_id=f"{prefix}_{col}",
            )
    with gr.Row():
        for col in NUMERIC_KEYS[10:]:
            inputs_map[col] = gr.Number(
                value=DEFAULT_PORT_FEATURES.get(col),
                label=col,
                elem_id=f"{prefix}_{col}",
            )

    gr.Markdown("### Variables catégorielles")
    with gr.Row():
        for col in CATEGORICAL_KEYS[:3]:
            inputs_map[col] = gr.Textbox(
                value=str(DEFAULT_PORT_FEATURES.get(col, "")),
                label=col,
                elem_id=f"{prefix}_{col}",
            )
    with gr.Row():
        for col in CATEGORICAL_KEYS[3:]:
            inputs_map[col] = gr.Textbox(
                value=str(DEFAULT_PORT_FEATURES.get(col, "")),
                label=col,
                elem_id=f"{prefix}_{col}",
            )

    return [inputs_map[k] for k in ALL_DEDICATED_KEYS]


def predict_single_form(model_key: str, *form_values: Any) -> tuple[str, str]:
    parsed = _build_features_from_form(*form_values)
    expected = registry.models_meta.get(model_key, {}).get("features", [])
    missing = [col for col in expected if parsed.get(col) is None]

    try:
        pred, info = registry.predict(model_key, parsed)
        pred = _to_json_safe(pred)
    except Exception as exc:
        return f"Erreur de prédiction : {exc}\n\n```text\n{traceback.format_exc()}\n```", ""

    summary = (
        f"**Modèle :** `{model_key}` ({info.get('estimator', 'N/A')} — `{info.get('task', 'N/A')}`)\n\n"
        f"**Cible (`{info.get('target', model_key)}`) :** `{pred}`"
    )
    meta_info = json.dumps(
        {
            "prediction": pred,
            "missing_features_filled_with_none": missing,
            "expected_features_count": len(expected),
        },
        indent=2,
        ensure_ascii=False,
    )
    return summary, meta_info


def reset_default_form() -> tuple[Any, ...]:
    return tuple(DEFAULT_PORT_FEATURES.get(k) for k in ALL_DEDICATED_KEYS)


def run_cascade_form(execution_order_json: str, *form_values: Any) -> tuple[str, str]:
    try:
        order = (
            json.loads(execution_order_json)
            if execution_order_json.strip()
            else _model_choices()
        )
        if not isinstance(order, list):
            return "Erreur : l'ordre d'exécution doit être une liste JSON `[...]`.", "{}"
    except json.JSONDecodeError as exc:
        return f"JSON invalide : {exc}", "{}"

    context: Dict[str, Any] = _build_features_from_form(*form_values)
    steps_log: list[Dict[str, Any]] = []

    for key in order:
        if key not in registry.models_meta:
            steps_log.append({
                "model_key": key,
                "status": "skipped",
                "error": f"Clé absente de metadata.json. Clés disponibles : {_model_choices()}",
            })
            continue

        info = registry.models_meta[key]
        target_name = info.get("target") or key
        expected = info.get("features", [])
        missing = [col for col in expected if context.get(col) is None]

        try:
            pred, _ = registry.predict(key, context)
            pred_safe = _to_json_safe(pred)

            # Réinjecte la prédiction sous la clé du modèle et le nom de la cible
            context[key] = pred_safe
            context[target_name] = pred_safe

            steps_log.append({
                "model_key": key,
                "target": target_name,
                "status": "ok",
                "prediction": pred_safe,
                "missing_features_filled_with_none": missing,
            })
        except Exception as exc:
            steps_log.append({
                "model_key": key,
                "target": target_name,
                "status": "error",
                "error": str(exc),
                "missing_features_filled_with_none": missing,
                "traceback": traceback.format_exc(),
            })

    md_lines = ["### Résultats en cascade\n"]
    for item in steps_log:
        if item.get("status") != "ok":
            md_lines.append(
                f"- **{item['model_key']}** (`{item.get('target')}`) : **erreur** — `{item.get('error')}`"
            )
        else:
            md_lines.append(
                f"- **{item['model_key']}** (`{item['target']}`) → **`{item['prediction']}`**"
            )

    return "\n".join(md_lines), json.dumps(steps_log, indent=2, ensure_ascii=False)


def build_gradio_app() -> gr.Blocks:
    choices = _model_choices()
    default_model = "duree_escale" if "duree_escale" in choices else (choices[0] if choices else "")
    single_inputs_map: Dict[str, gr.Component] = {}
    cascade_inputs_map: Dict[str, gr.Component] = {}

    with gr.Blocks(title="Aide à la Décision Portuaire — PAPN") as demo:
        gr.Markdown(
            f"# Aide à la Décision Portuaire — PAPN\n"
            f"**Modèles chargés :** `{len(registry.pipelines)}` / `{len(registry.models_meta)}`"
        )

        with gr.Tabs():
            with gr.Tab("Prédiction unitaire"):
                model_dd = gr.Dropdown(
                    choices=choices,
                    value=default_model,
                    label="Modèle cible",
                )

                single_form_components = _render_feature_form("single", single_inputs_map)

                with gr.Row():
                    btn_predict = gr.Button("Prédire", variant="primary")
                    btn_reset_single = gr.Button("Réinitialiser les valeurs par défaut")

                out_summary = gr.Markdown("En attente d'une prédiction...")
                out_details = gr.Code(language="json", label="Détails de sortie", lines=10)

                btn_predict.click(
                    fn=predict_single_form,
                    inputs=[model_dd, *single_form_components],
                    outputs=[out_summary, out_details],
                )
                btn_reset_single.click(
                    fn=reset_default_form,
                    inputs=[],
                    outputs=single_form_components,
                )

            with gr.Tab("Enchaînement (Interdépendance)"):
                gr.Markdown(
                    "Chaque prédiction est réinjectée dans le contexte (sous `model_key` et `target`) "
                    "pour les modèles suivants selon l'ordre choisi."
                )

                cascade_form_components = _render_feature_form("cascade", cascade_inputs_map)

                order_box = gr.Code(
                    value=json.dumps(choices, indent=2, ensure_ascii=False),
                    language="json",
                    label="Ordre d'exécution des modèles",
                    lines=6,
                )

                with gr.Row():
                    btn_cascade = gr.Button("Exécuter la chaîne", variant="primary")
                    btn_reset_cascade = gr.Button("Réinitialiser les valeurs par défaut")

                cascade_md = gr.Markdown("Prêt pour l'exécution en chaîne.")
                cascade_json = gr.Code(language="json", label="Journal détaillé", lines=14)

                btn_cascade.click(
                    fn=run_cascade_form,
                    inputs=[order_box, *cascade_form_components],
                    outputs=[cascade_md, cascade_json],
                )
                btn_reset_cascade.click(
                    fn=reset_default_form,
                    inputs=[],
                    outputs=cascade_form_components,
                )

    return demo


gradio_app = build_gradio_app()

if __name__ == "__main__":
    server_name = os.getenv("GRADIO_SERVER_NAME", "0.0.0.0")
    server_port = int(os.getenv("GRADIO_SERVER_PORT", "7860"))
    gradio_app.launch(
        server_name=server_name,
        server_port=server_port,
        auth=_resolve_gradio_auth(),
    )