# Handwritten Digit Recognition

An internship-ready handwritten digit recognition project with a premium Streamlit interface, a PyTorch CNN pipeline, live image prediction, and analytics for model evaluation.

## What this project includes

- A polished single-page app with luxury styling, premium typography, gradients, and glassmorphism-inspired panels
- CNN training controls for MNIST and an offline `Digits Demo` fallback dataset
- Evaluation analytics including test accuracy, macro F1, training curves, and a confusion matrix
- Live inference for uploaded handwritten digit images
- Modular Python code split into data, model, training, inference, and UI layers

## Project structure

```text
.
|-- app.py
|-- requirements.txt
|-- README.md
|-- .streamlit/
|   `-- config.toml
`-- src/
    |-- config.py
    |-- data.py
    |-- inference.py
    |-- model.py
    |-- pipeline.py
    `-- ui.py
```

## How to run

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Launch the app:

```bash
streamlit run app.py
```

## Recommended demo flow

1. Open the **Model Studio** tab.
2. Start with `Digits Demo` if you want a fast local check.
3. Switch to `MNIST` for the final showcase training run.
4. After training, go to **Prediction Lounge** and upload a digit image.

## Notes

- `MNIST` is the primary dataset for the internship project. It downloads automatically through `torchvision` the first time it is used.
- If downloading MNIST is blocked on the machine, the app still works with `Digits Demo`.
- Training artifacts are saved into `artifacts/` after the first successful run.
