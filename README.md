# 🌿 DoshaSense

**Discover your Ayurvedic constitution (Prakriti) in 15 questions.**

DoshaSense is a small Streamlit web app that asks a guided set of questions about your body, mind and habits, then uses a Random Forest classifier to predict whether your dominant dosha is **Vata**, **Pitta** or **Kapha**. It finishes with a personalised diet guide and a built-in chatbot for follow-up questions.

> ⚠️ Educational project only. It is not medical advice. Consult a qualified Ayurvedic practitioner before making health decisions.

## Features

- 15-question guided quiz with progress tracking
- ML-based Prakriti prediction with a per-dosha probability breakdown
- Personalised diet recommendations: foods to favour/avoid, meal tips, herbs
- Follow-up chatbot (diet, herbs, exercise, sleep, balancing your dosha)
- Auto-trains the model on first run if `model/prakriti_model.pkl` is missing

## Tech stack

Python · Streamlit · scikit-learn · pandas · NumPy

## Getting started

```bash
git clone https://github.com/<your-username>/doshasense.git
cd doshasense

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py
```

The app opens at http://localhost:8501.

### Retrain the model (optional)

```bash
python train_model.py
```

This regenerates `dataset/prakriti_dataset.csv` and `model/prakriti_model.pkl`.

## Project structure

```
├── app.py                  # Streamlit UI + chatbot logic
├── train_model.py          # Dataset generation and model training
├── dataset/
│   └── prakriti_dataset.csv
├── model/
│   └── prakriti_model.pkl
├── .streamlit/config.toml  # Theme
└── requirements.txt
```

## How it works

Each answer is encoded as 0, 1 or 2 (mapping to Vata, Pitta, Kapha tendencies). The 15 values form the feature vector for a Random Forest trained on a synthetic dataset generated in `train_model.py`. The model outputs class probabilities, shown as the dosha breakdown.

## Limitations

The training data is synthetic and generated from rule-based trait profiles, so predictions are indicative rather than clinically validated.

## License

Add a license of your choice (e.g. MIT) before publishing.
