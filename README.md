# 🌿 DoshaSense – Ayurvedic Prakriti Finder

**Discover your Ayurvedic constitution (Prakriti) through an interactive 15-question assessment.**

DoshaSense is a machine learning-based Streamlit application that predicts a user's dominant Ayurvedic Dosha — Vata, Pitta, or Kapha — based on answers about their physical characteristics, habits, and personality tendencies.

It combines a Random Forest classification model with personalised diet suggestions and a built-in rule-based chatbot for follow-up questions.

## ✨ Features

### 📝 Interactive Prakriti Assessment
- 15 guided questions about body, mind, and lifestyle characteristics.
- Interactive question flow with progress tracking.
- Three answer choices representing Vata, Pitta, and Kapha tendencies.

### 🤖 Machine Learning Prediction
- Random Forest Classifier.
- Predicts the dominant Dosha.
- Displays probability breakdowns for all three Doshas.
- Automatically trains the model if the saved model is unavailable.

### 🥗 Personalised Diet Recommendations
- Foods to favour and avoid.
- Meal timing and lifestyle suggestions.
- Dosha-specific dietary principles.
- Traditional Ayurvedic herb information.

### 💬 Built-in Chatbot
- Rule-based follow-up question answering.
- Information about Prakriti and Doshas.
- Diet and food recommendations.
- Exercise and sleep suggestions.
- Guidance about maintaining Dosha balance.

### 🎨 User Interface
- Interactive Streamlit interface.
- Custom styling and typography.
- Chat-style assessment experience.
- Visual Dosha probability breakdown.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming |
| Streamlit | Web application |
| NumPy | Numerical operations |
| Pandas | Dataset generation and handling |
| Scikit-learn | Random Forest model and evaluation |
| Pickle | Model serialization |
| HTML & CSS | Interface styling |

## 🧠 Machine Learning Workflow

1. Generate a synthetic Prakriti dataset containing 1,500 samples and 15 features.
2. Represent each characteristic using three possible tendency values:
   - `0` – Vata
   - `1` – Pitta
   - `2` – Kapha
3. Generate pure and mixed Dosha profiles with controlled variations.
4. Split the dataset into training and testing sets using an 80:20 ratio.
5. Train a Random Forest Classifier with 150 estimators.
6. Evaluate the model using accuracy, classification report, confusion matrix, and 5-fold cross-validation.
7. Save the trained model using Pickle.
8. Use the model to predict the dominant Dosha from the user's 15 answers.

## 📊 Model Configuration

| Parameter | Value |
|---|---|
| Algorithm | Random Forest Classifier |
| Number of Estimators | 150 |
| Maximum Depth | 8 |
| Minimum Samples Split | 6 |
| Minimum Samples Leaf | 3 |
| Maximum Features | sqrt |
| Class Weight | Balanced |
| Random State | 42 |

## 🚀 Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/rudrajpatel1802/doshasense.git
```

### 2. Navigate to the Project Directory

```bash
cd doshasense
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Activate it on macOS/Linux:

```bash
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser at:

`http://localhost:8501`

## 🔄 Retrain the Model

To generate a new synthetic dataset and train the Random Forest model manually:

```bash
python train_model.py
```

This generates:

- `dataset/prakriti_dataset.csv`
- `model/prakriti_model.pkl`

The application also automatically generates the model during its first launch if the saved model does not exist.

## 📁 Project Structure

```text
DoshaSense/
│
├── app.py
├── train_model.py
├── requirements.txt
├── .gitignore
│
├── dataset/
│   └── prakriti_dataset.csv
│
└── model/
    └── prakriti_model.pkl
```

The `dataset/` and `model/` directories are generated when the training process runs.

## ⚠️ Limitations and Disclaimer

- The model is trained on a synthetically generated dataset, not clinically collected patient data.
- Predictions reflect patterns in the generated training data and are not clinically validated.
- The chatbot uses predefined, rule-based responses rather than a large language model.
- Diet and herb suggestions are educational descriptions of traditional Ayurvedic concepts.

**DoshaSense is an educational machine learning project, not a medical diagnostic tool.** It should not replace professional medical advice or consultation with a qualified healthcare practitioner.

## 👨‍💻 Author

**Rudra Patel**

[GitHub Profile](https://github.com/rudrajpatel1802)

---

*DoshaSense – Explore your Prakriti, understand your Dosha.*
