from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))

from src.data import CLINICAL_FIELDS, DIAGNOSES, load_metadata
from src.images import image_paths
from src.models import hide_fields, metadata_input, predict
from src.refine import BLOCK_FIELDS


DIAGNOSIS_NAMES = [
    "ACK · Actinic keratosis",
    "BCC · Basal cell carcinoma",
    "MEL · Melanoma",
    "NEV · Nevus",
    "SCC · Squamous cell carcinoma",
    "SEK · Seborrheic keratosis",
]
MODEL_NAMES = {
    "fusion_standard": "Standard training",
    "fusion_masked": "25% masking during training",
}


@st.cache_resource
def load_run():
    processed = root / "data/processed"
    data = load_metadata(root / "data/metadata.csv")
    demo = joblib.load(processed / "fold1_demo.joblib")
    with np.load(processed / "resnet18_features.npz") as cache:
        if not np.array_equal(cache["image_ids"], data["img_id"].to_numpy(dtype=str)):
            raise ValueError("The cached image features do not match the metadata.")
        features = cache["features"]
    examples = data[data["img_id"].isin(demo["held_out_images"])]
    paths = image_paths(root / "data/images", examples["img_id"])
    return examples, features, paths, demo["models"]


st.set_page_config(page_title="Skin lesion metadata experiment", layout="wide")
st.title("Skin lesion metadata experiment")
st.caption("Research demo using held-out PAD-UFES-20 cases from fold 1. Not for medical diagnosis.")

with st.expander("How to read this experiment"):
    st.write(
        "Both models receive the same photo and the same available clinical fields. "
        "One was trained on the original records; the other practiced with 25% "
        "random masking during training. The controls below change inputs at "
        "prediction time only. They do not retrain either model."
    )

try:
    examples, features, paths, models = load_run()
except (FileNotFoundError, ValueError) as error:
    st.error(str(error))
    st.info("Place metadata and images under data/, then run python -m src.train.")
    st.stop()

controls, results = st.columns([1, 1.55], gap="large")
with controls:
    st.subheader("Held-out case")
    diagnosis = st.selectbox(
        "Recorded diagnosis", DIAGNOSES,
        format_func=lambda code: DIAGNOSIS_NAMES[DIAGNOSES.index(code)],
    )
    case_rows = examples.index[examples["diagnostic"] == diagnosis].tolist()
    case_number = st.selectbox("Example", range(1, len(case_rows) + 1))
    row = case_rows[case_number - 1]
    case = examples.loc[[row]]
    st.image(str(paths[case["img_id"].iloc[0]]), width=285)

    values = metadata_input(case, CLINICAL_FIELDS)
    recorded = values.columns[values.notna().iloc[0]].tolist()
    rate = st.select_slider(
        "Additional random fields to hide", options=[0, 25, 50],
        format_func=lambda n: f"{n}%",
    )
    preset = st.selectbox(
        "Or deliberately hide a field group",
        ["None", "Smoking only", "11 frequently missing fields"],
    )
    fields = st.multiselect(
        "Hide specific recorded fields", recorded,
        format_func=lambda field: field.replace("_", " "),
    )

    visible = hide_fields(values, rate / 100, seed=1000 + row)
    selected = fields.copy()
    if preset == "Smoking only":
        selected.append("smoke")
    elif preset == "11 frequently missing fields":
        selected.extend(BLOCK_FIELDS)
    for field in set(selected):
        visible[field] = np.nan

    hidden = values.notna() & visible.isna()
    hidden_count = int(hidden.iloc[0].sum())
    st.caption(f"{len(recorded)} recorded fields · {hidden_count} hidden for this comparison")
    with st.expander("Field availability"):
        availability = pd.Series("Recorded", index=CLINICAL_FIELDS)
        availability.loc[values.isna().iloc[0]] = "Missing in dataset"
        availability.loc[hidden.iloc[0]] = "Hidden for this run"
        st.dataframe(availability.rename("Status"), width="stretch")

with results:
    st.subheader("Predicted diagnosis scores")
    scores_table = pd.DataFrame(index=DIAGNOSIS_NAMES)
    for name, (model, preprocessor) in models.items():
        probabilities = predict(model, preprocessor, features[[row]], visible)
        scores_table[MODEL_NAMES[name]] = probabilities[0]

    for column, container in zip(scores_table.columns, st.columns(2)):
        container.metric(
            column, scores_table[column].idxmax().split(" · ")[0],
            f"{scores_table[column].max():.1%}",
            delta_color="off", delta_arrow="off",
        )
    chart = scores_table.copy()
    chart.index = DIAGNOSES
    chart.columns = ["Standard", "Masked training"]
    st.bar_chart(chart, horizontal=True, x_label="Diagnosis", y_label="Model score", stack=False)
    st.dataframe(scores_table.style.format("{:.1%}"), width="stretch")
    st.caption("These are model scores for one held-out case, not calibrated clinical probabilities.")

with st.expander("Deliverable 2: evaluation across all five folds"):
    metrics_path = root / "results/prototype_metrics.csv"
    if metrics_path.exists():
        metrics = pd.read_csv(metrics_path)
        table = metrics[metrics["metric"] == "balanced_accuracy"].drop(columns="metric")
        st.dataframe(table, hide_index=True, width="stretch")

with st.expander("Deliverable 3: refined comparisons"):
    metrics_path = root / "results/refinement_metrics.csv"
    if metrics_path.exists():
        table = pd.read_csv(metrics_path)
        columns = ["subset", "model", "balanced_accuracy", "ci_low", "ci_high", "macro_f1"]
        st.dataframe(table[columns].round(3), hide_index=True, width="stretch")
        st.caption("Biopsied-only results use a different group of cases; compare models within each subset.")
    else:
        st.info("Run python -m src.refine to add the new comparison results.")

with st.expander("Field masking effects across all five folds"):
    field_path = root / "results/refinement_field_masking.csv"
    if field_path.exists():
        effects = pd.read_csv(field_path)
        choice = st.selectbox("Model", sorted(effects["model"].unique()))
        view = effects[effects["model"] == choice].copy()
        view = view.sort_values("change_from_original")
        st.dataframe(view.round(3), hide_index=True, width="stretch")
        st.caption("Changes are descriptive sensitivity tests, not causal feature importance.")
    else:
        st.info("Run python -m src.refine to generate the field-masking results.")
