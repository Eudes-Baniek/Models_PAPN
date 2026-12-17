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


# --- AJOUT : Module Impact financier / ROI dynamique basé sur les modèles ---

def _format_fcfa(amount: float) -> str:
    return f"{amount:,.0f}".replace(",", " ") + " FCFA"


def simulate_financial_roi_from_model(
    model_key: str,
    duree_reelle_heures: float,
    cout_horaire_navire: float,
    cout_horaire_remorquage: float,
    nb_escales_an: float,
    part_remorquage_liee_au_gain: float,
    *form_values: Any,
) -> tuple[str, str]:
    parsed = _build_features_from_form(*form_values)

    try:
        pred, info = registry.predict(model_key, parsed)
        t_predit = float(_to_json_safe(pred))
    except Exception as exc:
        return (
            f"Erreur lors de la prédiction du modèle `{model_key}` : {exc}\n\n```text\n{traceback.format_exc()}\n```",
            "{}",
        )

    t_reel = max(0.0, float(duree_reelle_heures or 0.0))
    c_nav = max(0.0, float(cout_horaire_navire or 0.0))
    c_rem = max(0.0, float(cout_horaire_remorquage or 0.0))
    n_escales = max(0.0, float(nb_escales_an or 0.0))
    part_rem = min(100.0, max(0.0, float(part_remorquage_liee_au_gain or 0.0))) / 100.0

    # Écart réel - prédiction : positif = temps gagné, négatif = dépassement
    ecart_heures = t_reel - t_predit
    heures_gagnees = max(0.0, ecart_heures)
    heures_perdues = max(0.0, -ecart_heures)
    pct_ecart = ((t_reel - t_predit) / t_reel * 100.0) if t_reel > 0 else 0.0

    heures_an = n_escales * ecart_heures
    heures_mois = heures_an / 12.0

    impact_navire_escale = ecart_heures * c_nav
    impact_remorquage_escale = ecart_heures * part_rem * c_rem
    impact_total_escale = impact_navire_escale + impact_remorquage_escale

    impact_navire_an = impact_navire_escale * n_escales
    impact_navire_mois = impact_navire_an / 12.0

    impact_remorquage_an = impact_remorquage_escale * n_escales
    impact_remorquage_mois = impact_remorquage_an / 12.0

    impact_total_an = impact_total_escale * n_escales
    impact_total_mois = impact_total_an / 12.0

    statut = (
        f" **Économie réalisée** : `{heures_gagnees:.2f} h` gagnées par escale ({pct_ecart:.1f} %)"
        if ecart_heures >= 0
        else f" **Dépassement / alerte surcoût** : `{heures_perdues:.2f} h` au-dessus de la référence ({abs(pct_ecart):.1f} %)"
    )

    summary_md = (
        f"### Impact financier calculé depuis le modèle `{model_key}`\n\n"
        f"- **Durée réelle / référence saisie :** `{t_reel:.2f} h`\n"
        f"- **Durée prédite par le modèle :** `{t_predit:.2f} h`\n"
        f"- **Écart (Réel − Prédit) :** `{ecart_heures:+.2f} h` — {statut}\n\n"
        f"| Indicateur | Par escale | Mensuel (extrapolé) | Annuel ({n_escales:.0f} escales) |\n"
        f"| :--- | :---: | :---: | :---: |\n"
        f"| **Impact total net** | **{_format_fcfa(impact_total_escale)}** | **{_format_fcfa(impact_total_mois)}** | **{_format_fcfa(impact_total_an)}** |\n"
        f"| Temps navire / surestaries | {_format_fcfa(impact_navire_escale)} | {_format_fcfa(impact_navire_mois)} | {_format_fcfa(impact_navire_an)} |\n"
        f"| Remorquage ({part_rem * 100:.0f} % de l'écart) | {_format_fcfa(impact_remorquage_escale)} | {_format_fcfa(impact_remorquage_mois)} | {_format_fcfa(impact_remorquage_an)} |"
    )

    details_json = json.dumps(
        {
            "model_key": model_key,
            "target": info.get("target", model_key),
            "duree_reelle_heures": t_reel,
            "duree_predite_heures": round(t_predit, 4),
            "ecart_reel_moins_predit_heures": round(ecart_heures, 4),
            "ecart_pourcent": round(pct_ecart, 2),
            "impact_total_escale_fcfa": round(impact_total_escale, 2),
            "impact_total_mois_fcfa": round(impact_total_mois, 2),
            "impact_total_an_fcfa": round(impact_total_an, 2),
            "heures_nettes_mois": round(heures_mois, 2),
            "heures_nettes_an": round(heures_an, 2),
        },
        indent=2,
        ensure_ascii=False,
    )
    return summary_md, details_json


def build_gradio_app() -> gr.Blocks:
    choices = _model_choices()
    default_model = "duree_escale" if "duree_escale" in choices else (choices[0] if choices else "")
    single_inputs_map: Dict[str, gr.Component] = {}
    cascade_inputs_map: Dict[str, gr.Component] = {}
    roi_inputs_map: Dict[str, gr.Component] = {}

    with gr.Blocks(title="Aide à la Décision Portuaire — PAPN") as demo:
        gr.Markdown(
            f"# Prévisions opérationnelles Portuaire — PAPN\n"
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

            with gr.Tab("Impact financier / ROI"):
                gr.Markdown(
                    "Le gain en heures est **calculé automatiquement** à partir de l'écart "
                    "`Durée réelle / référence − Prédiction du modèle`."
                )

                with gr.Row():
                    roi_model_dd = gr.Dropdown(
                        choices=choices,
                        value=default_model,
                        label="Modèle de durée à comparer",
                    )
                    roi_duree_reelle = gr.Number(
                        value=24.0,
                        label="Durée réelle / historique observée (heures)",
                        minimum=0,
                    )

                with gr.Row():
                    roi_cout_navire = gr.Number(
                        value=0,
                        label="Coût horaire navire / surestaries (FCFA / h)",
                        minimum=0,
                    )
                    roi_cout_remorquage = gr.Number(
                        value=0,
                        label="Coût horaire remorquage (FCFA / h)",
                        minimum=0,
                    )
                    roi_nb_escales = gr.Number(
                        value=1,
                        label="Nombre d'escales / an (extrapolation)",
                        minimum=1,
                    )
                    roi_part_rem = gr.Slider(
                        minimum=0,
                        maximum=100,
                        step=5,
                        value=50,
                        label="Part de l'écart impactant le remorquage (%)",
                    )

                roi_form_components = _render_feature_form("roi", roi_inputs_map)

                with gr.Row():
                    btn_calc_roi = gr.Button(
                        "Prédire et calculer l'impact financier (FCFA)",
                        variant="primary",
                    )
                    btn_reset_roi = gr.Button("Réinitialiser les variables du navire")

                roi_summary_md = gr.Markdown(
                    "Saisissez la **durée réelle**, vos **tarifs horaires PAPN** (en FCFA/h) et les caractéristiques du navire."
                )
                roi_details_json = gr.Code(language="json", label="Détails du calcul ROI", lines=12)

                btn_calc_roi.click(
                    fn=simulate_financial_roi_from_model,
                    inputs=[
                        roi_model_dd,
                        roi_duree_reelle,
                        roi_cout_navire,
                        roi_cout_remorquage,
                        roi_nb_escales,
                        roi_part_rem,
                        *roi_form_components,
                    ],
                    outputs=[roi_summary_md, roi_details_json],
                )
                btn_reset_roi.click(
                    fn=reset_default_form,
                    inputs=[],
                    outputs=roi_form_components,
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