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

# Correspondance entre modèle / cible et colonne réelle de Base_remorquage.xlsx
TARGET_TO_EXCEL_COL: Dict[str, str] = {
    "duree_escale": "Duree_escale",
    "duree_en_rade": "Duree_en_rade",
    "attente_rade": "Duree_en_rade",
    "duree_rotation": "Duree_rotation",
    "duree_operationnelle": "Duree_operationnelle",
    "duree_preparation": "Duree_préparation",
    "nb_heure_manoeuvre_entree": "nb_heure_manoeuvre_entree",
    "nb_heure_manoeuvre_sortie": "nb_heure_manoeuvre_sortie",
    "tonne_heure_op": "Tonne/heure op",
    "tonnage_heure": "Tonnage/heure au poste à quai",
    "tonne_m_lineaire": "Tonne/m linéaire",
    "nb_remorqueurs_entree": "nb_remorqueurs_entree",
    "nb_remorqueurs_sortie": "nb_remorqueurs_sortie",
    "nb_fournitures_entree": "nb_fournitures_entree",
    "nb_fournitures_sortie": "nb_fournitures_sortie",
}

# Moyennes globales de secours par colonne (issues de Base_remorquage.xlsx, onglet Base)
FALLBACK_COL_GLOBAL_MEANS: Dict[str, float] = {
    "Duree_escale": 48.79,
    "Duree_en_rade": 58.71,
    "Duree_rotation": 101.09,
    "Duree_operationnelle": 139.92,
    "Duree_préparation": 6113.64,
    "nb_heure_manoeuvre_entree": 1.49,
    "nb_heure_manoeuvre_sortie": 1.27,
    "Tonne/heure op": 137.94,
    "Tonnage/heure au poste à quai": 0.0,
    "Tonne/m linéaire": 60.43,
    "nb_remorqueurs_entree": 1.78,
    "nb_remorqueurs_sortie": 1.71,
    "nb_fournitures_entree": 1.14,
    "nb_fournitures_sortie": 1.09,
}

# Moyennes par type de navire pour Duree_escale (issues de Base_remorquage.xlsx, onglet Base, n=2386)
EMPIRICAL_TYPE_MEANS: Dict[str, float] = {
    "AHTS": 53.33,
    "BARGE": 74.57,
    "BULK CARRIER": 96.71,
    "CABOTEUR": 49.38,
    "CARGO FRIG": 45.82,
    "CHALUTIER": 64.0,
    "CONTAINER SHIP": 40.07,
    "DECK CARGO SHIP": 24.0,
    "DRAGUE": 64.0,
    "FEEDER": 39.97,
    "GENERAL CARGO SHIP": 65.2,
    "HOPPER DREDGER": 50.5,
    "MILITARY": 60.0,
    "OFFSHORE SUPPORT": 50.67,
    "OTHERS": 54.86,
    "PASSENGER SHIP": 54.86,
    "PLATFORME": 62.22,
    "RESEARCH VESSEL": 52.8,
    "RORO": 34.53,
    "SUPPLY SHIP": 55.96,
    "SURVEY": 48.0,
    "TANKER SHIP": 51.63,
}
EMPIRICAL_GLOBAL_MEAN: float = 48.79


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
                f"- **{item['model_key']}** (`{item.get('target')}`) → **`{item['prediction']}`**"
            )

    return "\n".join(md_lines), json.dumps(steps_log, indent=2, ensure_ascii=False)


# --- AJOUT : Module Impact financier / ROI dynamique par modèle, navire et type ---

def _format_fcfa(amount: float) -> str:
    return f"{amount:,.0f}".replace(",", " ") + " FCFA"


def _resolve_excel_column_for_model(model_key: str) -> str:
    meta = registry.models_meta.get(model_key, {})
    candidates = [
        (model_key or "").strip().lower(),
        str(meta.get("target") or "").strip().lower(),
    ]
    for cand in candidates:
        if not cand:
            continue
        if cand in TARGET_TO_EXCEL_COL:
            return TARGET_TO_EXCEL_COL[cand]
        for k, col in TARGET_TO_EXCEL_COL.items():
            if k in cand or cand in k:
                return col
    return "Duree_escale"


def _load_reference_maps() -> tuple[
    Dict[str, Dict[str, float]],
    Dict[str, Dict[str, float]],
    Dict[str, float],
    list[str],
]:
    col_type_means: Dict[str, Dict[str, float]] = {
        col: {} for col in FALLBACK_COL_GLOBAL_MEANS
    }
    col_type_means["Duree_escale"].update(EMPIRICAL_TYPE_MEANS)

    col_ship_means: Dict[str, Dict[str, float]] = {
        col: {} for col in FALLBACK_COL_GLOBAL_MEANS
    }
    col_global_means: Dict[str, float] = dict(FALLBACK_COL_GLOBAL_MEANS)
    ship_names: set[str] = set()

    candidate_paths = [
        "Base_remorquage.xlsx",
        os.path.join("artifacts", "Base_remorquage.xlsx"),
    ]
    excel_path = next((p for p in candidate_paths if os.path.exists(p)), None)

    if excel_path:
        try:
            import pandas as pd

            xls = pd.ExcelFile(excel_path)
            sheet_name = "Base" if "Base" in xls.sheet_names else xls.sheet_names[0]
            df = pd.read_excel(excel_path, sheet_name=sheet_name)
            type_series = (
                df["Type"].astype(str).str.strip().str.upper()
                if "Type" in df.columns
                else None
            )
            ship_series = (
                df["Gemi_Adi"].astype(str).str.strip().str.upper()
                if "Gemi_Adi" in df.columns
                else None
            )
            if ship_series is not None:
                ship_names.update(
                    s for s in ship_series.dropna().unique() if s and s != "NAN"
                )

            for col in FALLBACK_COL_GLOBAL_MEANS:
                if col not in df.columns:
                    continue
                num_s = pd.to_numeric(df[col], errors="coerce")
                valid = df.assign(_v=num_s).dropna(subset=["_v"])
                if valid.empty:
                    continue
                col_global_means[col] = round(float(valid["_v"].mean()), 2)
                if type_series is not None:
                    t_grp = (
                        valid.groupby(type_series.loc[valid.index])["_v"]
                        .mean()
                        .round(2)
                        .to_dict()
                    )
                    col_type_means[col].update(t_grp)
                if ship_series is not None:
                    s_grp = (
                        valid.groupby(ship_series.loc[valid.index])["_v"]
                        .mean()
                        .round(2)
                        .to_dict()
                    )
                    col_ship_means[col].update(s_grp)
        except Exception:
            pass

    ship_choices = ["(Par type de navire)"] + sorted(ship_names)
    return col_type_means, col_ship_means, col_global_means, ship_choices


(
    _COL_TYPE_MEANS,
    _COL_SHIP_MEANS,
    _COL_GLOBAL_MEANS,
    _SHIP_CHOICES,
) = _load_reference_maps()


def get_real_reference_duration(
    model_key: str,
    navire_selection: str,
    *form_values: Any,
) -> float:
    parsed = _build_features_from_form(*form_values)
    col = _resolve_excel_column_for_model(model_key)

    nav_key = (navire_selection or "").strip().upper()
    if (
        nav_key
        and nav_key != "(PAR TYPE DE NAVIRE)"
        and nav_key in _COL_SHIP_MEANS.get(col, {})
    ):
        return round(float(_COL_SHIP_MEANS[col][nav_key]), 2)

    type_key = str(parsed.get("Type") or "").strip().upper()
    if type_key in _COL_TYPE_MEANS.get(col, {}):
        return round(float(_COL_TYPE_MEANS[col][type_key]), 2)

    if col in _COL_GLOBAL_MEANS:
        return round(float(_COL_GLOBAL_MEANS[col]), 2)

    return round(float(EMPIRICAL_GLOBAL_MEAN), 2)


def simulate_financial_roi_from_model(
    model_key: str,
    navire_selection: str,
    duree_reelle_heures: float,
    cout_horaire_navire: float,
    cout_horaire_remorquage: float,
    nb_escales_an: float,
    part_remorquage_liee_au_gain: float,
    *form_values: Any,
) -> tuple[str, str]:
    parsed = _build_features_from_form(*form_values)
    ref_col = _resolve_excel_column_for_model(model_key)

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
        f" **Économie réalisée** : `{heures_gagnees:.2f}` gagnés par escale ({pct_ecart:.1f} %)"
        if ecart_heures >= 0
        else f" **Dépassement / alerte surcoût** : `{heures_perdues:.2f}` au-dessus de la référence ({abs(pct_ecart):.1f} %)"
    )

    summary_md = (
        f"### Impact financier calculé depuis le modèle `{model_key}`\n\n"
        f"- **Colonne de référence (`Base_remorquage.xlsx`) :** `{ref_col}`\n"
        f"- **Valeur réelle de référence :** `{t_reel:.2f}`\n"
        f"- **Valeur prédite par le modèle :** `{t_predit:.2f}`\n"
        f"- **Écart (Référence − Prédit) :** `{ecart_heures:+.2f}` — {statut}\n\n"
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
            "reference_column": ref_col,
            "navire_selectionne": navire_selection,
            "ship_type": parsed.get("Type"),
            "valeur_reference_reelle": t_reel,
            "valeur_predite": round(t_predit, 4),
            "ecart_reference_moins_predit": round(ecart_heures, 4),
            "ecart_pourcent": round(pct_ecart, 2),
            "impact_total_escale_fcfa": round(impact_total_escale, 2),
            "impact_total_mois_fcfa": round(impact_total_mois, 2),
            "impact_total_an_fcfa": round(impact_total_an, 2),
            "volume_net_mois": round(heures_mois, 2),
            "volume_net_an": round(heures_an, 2),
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
                    "La valeur de référence utilise la moyenne réelle correspondante au **modèle choisi** "
                    "(`Duree_en_rade`, `Duree_escale`, `Tonne/heure op`, `Tonne/m linéaire`, remorqueurs, fournitures...) "
                    "selon le navire (`Gemi_Adi`) ou son type (`Type`) dans `Base_remorquage.xlsx` (modifiable à la main avant calcul)."
                )

                roi_form_components = _render_feature_form("roi", roi_inputs_map)
                initial_ref_duration = get_real_reference_duration(
                    default_model,
                    "(Par type de navire)",
                    *(DEFAULT_PORT_FEATURES.get(k) for k in ALL_DEDICATED_KEYS),
                )

                with gr.Row():
                    roi_model_dd = gr.Dropdown(
                        choices=choices,
                        value=default_model,
                        label="Modèle à comparer",
                    )
                    roi_navire_dd = gr.Dropdown(
                        choices=_SHIP_CHOICES,
                        value="(Par type de navire)",
                        label="Navire (Gemi_Adi, optionnel)",
                    )
                    roi_duree_reelle = gr.Number(
                        value=initial_ref_duration,
                        label="Valeur réelle de référence (modifiable)",
                        minimum=0,
                    )
                    btn_load_ref = gr.Button("Charger réf. réelle (modèle / navire / type)")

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

                with gr.Row():
                    btn_calc_roi = gr.Button(
                        "Prédire et calculer l'impact financier (FCFA)",
                        variant="primary",
                    )
                    btn_reset_roi = gr.Button("Réinitialiser les variables du navire")

                roi_summary_md = gr.Markdown(
                    "Choisissez le **modèle**, le **navire** ou le **type de navire**, cliquez sur **Charger réf. réelle**, renseignez vos **tarifs horaires (FCFA/h)** puis lancez le calcul."
                )
                roi_details_json = gr.Code(language="json", label="Détails du calcul ROI", lines=12)

                roi_model_dd.change(
                    fn=get_real_reference_duration,
                    inputs=[roi_model_dd, roi_navire_dd, *roi_form_components],
                    outputs=roi_duree_reelle,
                )
                roi_navire_dd.change(
                    fn=get_real_reference_duration,
                    inputs=[roi_model_dd, roi_navire_dd, *roi_form_components],
                    outputs=roi_duree_reelle,
                )
                btn_load_ref.click(
                    fn=get_real_reference_duration,
                    inputs=[roi_model_dd, roi_navire_dd, *roi_form_components],
                    outputs=roi_duree_reelle,
                )
                btn_calc_roi.click(
                    fn=simulate_financial_roi_from_model,
                    inputs=[
                        roi_model_dd,
                        roi_navire_dd,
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