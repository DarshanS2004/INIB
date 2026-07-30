from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data import DatasetName, dataset_facts, get_class_distribution, get_preview_samples
from src.inference import predict_digit, preprocess_image
from src.pipeline import TrainingConfig, load_metrics, model_exists, train_digit_model
from src.ui import feature_tile, inject_luxury_css, metric_card, render_hero, section_heading

st.set_page_config(
    page_title="Handwritten Digit Recognition",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_luxury_css()
render_hero()


@st.cache_data(show_spinner=False)
def load_preview_data(dataset_name: DatasetName):
    return get_preview_samples(dataset_name), get_class_distribution(dataset_name), dataset_facts(dataset_name)


def _history_figure(history: dict) -> go.Figure:
    epochs = list(range(1, len(history["train_loss"]) + 1))
    figure = go.Figure()
    figure.add_trace(go.Scatter(x=epochs, y=history["train_accuracy"], mode="lines+markers", name="Train Accuracy"))
    figure.add_trace(go.Scatter(x=epochs, y=history["val_accuracy"], mode="lines+markers", name="Validation Accuracy"))
    figure.update_layout(
        title="Training Accuracy Progression",
        xaxis_title="Epoch",
        yaxis_title="Accuracy",
        paper_bgcolor="rgba(255,255,255,0)",
        plot_bgcolor="rgba(255,255,255,0)",
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return figure


def _confusion_figure(matrix: list[list[int]]) -> go.Figure:
    figure = px.imshow(
        matrix,
        labels=dict(x="Predicted Digit", y="Actual Digit", color="Count"),
        x=[str(index) for index in range(10)],
        y=[str(index) for index in range(10)],
        color_continuous_scale="Tealgrn",
        aspect="auto",
    )
    figure.update_layout(
        paper_bgcolor="rgba(255,255,255,0)",
        plot_bgcolor="rgba(255,255,255,0)",
        margin=dict(l=20, r=20, t=40, b=20),
    )
    return figure


def _probability_figure(distribution: list[dict]) -> go.Figure:
    frame = pd.DataFrame(distribution)
    figure = px.bar(
        frame,
        x="digit",
        y="confidence",
        color="confidence",
        color_continuous_scale=["#dff7f4", "#0f766e", "#b88917"],
        text_auto=".1%",
    )
    figure.update_layout(
        showlegend=False,
        xaxis_title="Digit",
        yaxis_title="Confidence",
        paper_bgcolor="rgba(255,255,255,0)",
        plot_bgcolor="rgba(255,255,255,0)",
        margin=dict(l=20, r=20, t=30, b=20),
    )
    figure.update_traces(textposition="outside")
    return figure


with st.sidebar:
    st.markdown("### Control Lounge")
    selected_dataset: DatasetName = st.selectbox("Dataset profile", ["Digits Demo", "MNIST"])
    st.caption("The app opens with `Digits Demo` for offline reliability. Switch to `MNIST` for the final showcase dataset.")
    training_epochs = st.slider("Epochs", min_value=2, max_value=10, value=4)
    batch_size = st.select_slider("Batch size", options=[32, 64, 128, 256], value=128)
    subset_ratio = st.slider("Training subset ratio", min_value=0.2, max_value=1.0, value=0.55, step=0.05)
    learning_rate = st.select_slider("Learning rate", options=[0.0003, 0.0005, 0.001, 0.002], value=0.001)
    st.caption("Use a smaller subset for faster demos, then switch to full data for showcase runs.")

metrics = load_metrics()
preview_warning = None

try:
    preview_items, class_distribution, facts = load_preview_data(selected_dataset)
except Exception:
    preview_warning = (
        "MNIST preview assets could not be loaded on this machine right now, so the interface is showing the offline demo dataset instead."
    )
    preview_items, class_distribution, facts = load_preview_data("Digits Demo")

overview_left, overview_mid, overview_right, overview_last = st.columns(4)
with overview_left:
    metric_card("Project Mode", "Deluxe", "Luxury UI with an end-to-end CNN workflow")
with overview_mid:
    metric_card("Dataset", selected_dataset, facts["Input Shape"])
with overview_right:
    accuracy_value = f"{metrics['test']['accuracy']:.1%}" if metrics else "Not Trained"
    metric_card("Best Accuracy", accuracy_value, "Updates when a checkpoint is trained")
with overview_last:
    checkpoint_note = "Ready" if model_exists() else "Awaiting first training run"
    metric_card("Checkpoint", "Online" if model_exists() else "Offline", checkpoint_note)

tab_overview, tab_training, tab_prediction, tab_architecture = st.tabs(
    ["Experience", "Model Studio", "Prediction Lounge", "Architecture"]
)

with tab_overview:
    section_heading(
        "Project Experience",
        "This workspace turns a classic CNN internship task into a premium ML product demo with analytics, live prediction, and visual storytelling.",
    )
    if preview_warning:
        st.warning(preview_warning)
    feature_columns = st.columns(3)
    feature_specs = [
        ("Elegant Model Flow", "Train a convolutional neural network with adjustable epochs, learning rate, and dataset scale."),
        ("Insightful Evaluation", "Track accuracy, inspect a confusion matrix, and understand where the recognizer excels."),
        ("Prediction Lounge", "Upload fresh handwritten digits and receive polished, confidence-aware predictions."),
    ]
    for column, (title, body) in zip(feature_columns, feature_specs, strict=False):
        with column:
            feature_tile(title, body)

    st.markdown("<div class='caption-chip'>Dataset preview</div>", unsafe_allow_html=True)
    preview_columns = st.columns(6)
    for index, item in enumerate(preview_items[:12]):
        with preview_columns[index % 6]:
            st.image(item["image"], caption=f"Digit {item['label']}", use_container_width=True, clamp=True)

    chart_col, facts_col = st.columns([1.3, 1])
    with chart_col:
        distribution_frame = pd.DataFrame(
            {"digit": list(class_distribution.keys()), "count": list(class_distribution.values())}
        )
        figure = px.area(
            distribution_frame,
            x="digit",
            y="count",
            markers=True,
            color_discrete_sequence=["#0f766e"],
        )
        figure.update_layout(
            title="Class Balance",
            paper_bgcolor="rgba(255,255,255,0)",
            plot_bgcolor="rgba(255,255,255,0)",
            margin=dict(l=20, r=20, t=60, b=20),
        )
        st.plotly_chart(figure, use_container_width=True)

    with facts_col:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("#### Dataset Profile")
        for label, value in facts.items():
            st.markdown(f"**{label}:** {value}")
        st.markdown(
            """
            **Best for showcase:** Use MNIST for your final presentation.

            **Best for quick demo:** Use Digits Demo if you want a faster local training loop.
            """
        )
        st.markdown("</div>", unsafe_allow_html=True)

with tab_training:
    section_heading(
        "Model Studio",
        "Train the recognizer, save a reusable checkpoint, and inspect how the network improves across epochs.",
    )
    config = TrainingConfig(
        dataset_name=selected_dataset,
        epochs=training_epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        subset_ratio=subset_ratio,
    )

    training_col, status_col = st.columns([1, 1.2])
    with training_col:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("#### Training Blueprint")
        st.write(
            {
                "dataset": config.dataset_name,
                "epochs": config.epochs,
                "batch_size": config.batch_size,
                "learning_rate": config.learning_rate,
                "subset_ratio": config.subset_ratio,
            }
        )
        train_requested = st.button("Train Recognition Model", use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with status_col:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("#### Studio Notes")
        st.markdown(
            """
            - Start with `0.55` subset ratio for faster iteration.
            - Move to `1.0` for your final accuracy showcase.
            - A saved checkpoint powers the Prediction Lounge instantly.
            """
        )
        st.markdown("</div>", unsafe_allow_html=True)

    if train_requested:
        progress_bar = st.progress(0)
        status_box = st.empty()

        def report_progress(epoch: int, total_epochs: int, message: str) -> None:
            progress_bar.progress(epoch / total_epochs)
            status_box.info(message)

        with st.spinner("Training the CNN and preparing analytics..."):
            try:
                metrics = train_digit_model(config, progress_callback=report_progress)
                load_preview_data.clear()
                st.success("Training completed and the checkpoint is now ready for live predictions.")
            except Exception as error:
                st.error(
                    "Training could not complete. If MNIST download is blocked on this machine, switch to Digits Demo to continue locally."
                )
                st.exception(error)

    if metrics:
        result_left, result_mid, result_right = st.columns(3)
        with result_left:
            metric_card("Test Accuracy", f"{metrics['test']['accuracy']:.2%}", "Recognition quality on held-out digits")
        with result_mid:
            metric_card("Macro F1", f"{metrics['test']['macro_avg_f1']:.2%}", "Balanced performance across all classes")
        with result_right:
            trained_display = metrics["trained_at"].replace("T", " ").split(".")[0]
            metric_card("Last Training", trained_display, metrics["dataset"]["source"])

        history_col, matrix_col = st.columns([1.1, 0.9])
        with history_col:
            st.plotly_chart(_history_figure(metrics["history"]), use_container_width=True)
        with matrix_col:
            st.plotly_chart(_confusion_figure(metrics["confusion_matrix"]), use_container_width=True)
    else:
        st.info("No checkpoint yet. Train the model here to unlock evaluation visuals and live inference.")

with tab_prediction:
    section_heading(
        "Prediction Lounge",
        "Upload a handwritten digit image and let the trained recognizer score every class with confidence-aware output.",
    )
    uploaded_file = st.file_uploader("Upload a digit image", type=["png", "jpg", "jpeg"])
    if not model_exists():
        st.warning("Train a model in Model Studio before running live predictions.")

    if uploaded_file is not None:
        image_bytes = uploaded_file.getvalue()
        original_image, processed_image = preprocess_image(image_bytes)
        preview_col, result_col = st.columns([0.8, 1.2])
        with preview_col:
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            st.markdown("#### Uploaded vs Processed")
            image_left, image_right = st.columns(2)
            with image_left:
                st.image(original_image, caption="Original", use_container_width=True)
            with image_right:
                st.image(processed_image, caption="Model View", use_container_width=True, clamp=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with result_col:
            if model_exists():
                try:
                    prediction = predict_digit(image_bytes)
                    st.markdown(
                        f"""
                        <div class="digit-preview">
                            <div>Predicted Digit</div>
                            <div class="digit-number">{prediction["prediction"]}</div>
                            <div>Confidence {prediction["top_confidence"]:.2%} • Model trained on {prediction["dataset_name"]}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.plotly_chart(_probability_figure(prediction["distribution"]), use_container_width=True)
                except Exception as error:
                    st.error("Prediction failed. Re-train the model and try another image.")
                    st.exception(error)
            else:
                st.info("The image preprocessing preview is ready. Train the model to see recognition results here.")

        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("#### Capture Tips")
        st.markdown(
            """
            - Use a dark digit on a plain, light background.
            - Keep one digit centered in the image.
            - Avoid extra shadows, borders, or multiple numbers in one frame.
            """
        )
        st.markdown("</div>", unsafe_allow_html=True)

with tab_architecture:
    section_heading(
        "Architecture",
        "The project is structured like a real product demo: modular ML code, reusable checkpoints, and a premium front-end layer.",
    )
    arch_columns = st.columns(4)
    arch_steps = [
        ("1. Data Intake", "MNIST is the primary training source, while Digits Demo keeps the app functional offline."),
        ("2. CNN Feature Learning", "A compact convolutional network learns shapes, curves, and local stroke patterns."),
        ("3. Evaluation Layer", "Validation accuracy, test accuracy, macro F1, and confusion matrices show model quality."),
        ("4. Live Inference", "Uploaded digits are cleaned, centered, resized, and scored with class probabilities."),
    ]
    for column, (title, body) in zip(arch_columns, arch_steps, strict=False):
        with column:
            feature_tile(title, body)

    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown("#### Project Stack")
    st.markdown(
        """
        - **Frontend:** Streamlit with custom luxury CSS, gradients, glass cards, and premium typography
        - **Modeling:** PyTorch convolutional neural network for multi-class digit recognition
        - **Analytics:** Plotly dashboards for training curves, confidence bars, and confusion matrices
        - **Artifacts:** Saved checkpoint plus JSON metrics for repeatable demos
        """
    )
    st.markdown("</div>", unsafe_allow_html=True)
