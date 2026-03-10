# 🌸 PMS Severity Prediction & Lifestyle Risk Factor Analysis
 
> Hunniyah Jahangir 

A machine learning project that predicts and classifies **Premenstrual Syndrome (PMS) severity** using unsupervised clustering and supervised classification. Built on self-reported survey data from the **South Asian subcontinent** and deployed as an interactive Streamlit web application.

---

## 📁 Project Structure


```
PMS-SEVERITY-ANALYSIS/
│
├── dataset/
│   └── Premenstrual Symptoms (PMS) (Responses).xlsx   # Raw survey data
│
├── models/
│   └── logreg_pms_model.pkl                           # Trained Logistic Regression model
│
├── notebooks/
│   └── full_pms_prediction pipeline.ipynb             # Full ML pipeline (EDA → training → evaluation)
│
├── reports/
│   ├── report.docx                                    # Project report (Word)
│   ├── report.pdf                                     # Project report (PDF)
│   └── PMS ppt.ppt                                     # Project presentation (PPT)
│
├── pms_predictor_app.py                               # Streamlit web app
├── requirements.txt                                   # Python dependencies
├── .gitignore
└── README.md
```

---

## 🧠 Problem Statement

Premenstrual Syndrome (PMS) affects a wide range of individuals with symptoms spanning emotional, physical, and behavioral domains. Due to the **variability and subjectivity** of self-reported symptom data — especially in South Asian populations where cultural and lifestyle factors differ significantly from Western research contexts — this project applies machine learning to both **classify PMS severity** and **identify key lifestyle and dietary risk factors** influencing it.

---

## 📊 Dataset

- **Source:** Google Forms survey conducted over 2–3 weeks
- **Responses:** 343 valid responses from individuals in the South Asian subcontinent
- **Variables collected:**
  - PMS symptom severity (17 symptoms)
  - Lifestyle factors (sleep, stress, caffeine/chai intake, physical activity)
  - Dietary habits (fruit/vegetable intake, processed/fast food, balanced diet)

---

## ⚙️ Methodology

### 1. Preprocessing
- Categorical variables encoded to numerical formats
- Symptom severity mapped to a **0–4 ordinal scale** (None → Very Severe)
- Nutritional risk flags derived from dietary responses (e.g., iron deficiency risk from tiredness + low iron-rich food intake)
- Missing data handled via imputation or exclusion
- Features standardized for clustering and classification

### 2. Unsupervised Clustering
Two algorithms were applied and compared to uncover natural symptom groupings:

| Algorithm | Result |
|---|---|
| **KMeans** ✅ | Produced 4 clean, clinically interpretable clusters |
| **GMM** | Clusters overlapped, especially merging moderate and severe |

**KMeans was chosen** as it better separated emotional vs physical dominant symptom patterns.

#### KMeans Cluster Profiles (4 clusters):

| Cluster | Label | Description |
|---|---|---|
| 0 | Minimal / No PMS | Low scores across all symptom categories |
| 1 | Severe Full-Body PMS | High scores in both physical and emotional symptoms |
| 2 | Moderate Mixed PMS | Moderate severity with a mix of symptom types |
| 3 | Severe Emotional PMS | Severe emotional symptoms dominate (depression, anxiety, mood swings) |

> Cluster distribution: Moderate Mixed PMS (34.1%) · Minimal/No PMS (30.6%) · Severe Emotional PMS (22.2%) · Severe Full-Body PMS (13.1%)

### 3. Supervised Classification — Logistic Regression
KMeans cluster labels (0–3) were used as target classes for a **Logistic Regression** classifier.

| Metric | Value |
|---|---|
| Accuracy | **97.1%** |
| Precision | 97.4% |
| Recall | 93.8% |
| F1 Score | 95.0% |

The model performs especially well on high-severity clusters (1 and 3), with minor confusion between moderate and minimal clusters — expected due to natural symptom overlap.

### 4. Lifestyle & Dietary Risk Factor Analysis
A **Random Forest** and **Logistic Regression** model were used to evaluate lifestyle and nutritional variables alongside symptoms.

**Factors that increase PMS severity:**

| Factor | Why It Matters |
|---|---|
| Caffeine & Chai intake | Heightens anxiety, disrupts hormonal balance |
| High stress levels | Elevated cortisol affects hormonal cycles and mood |
| Poor sleep quality | Linked to mood disorders and fatigue |
| Iron, B6, B12, Magnesium deficiency | Essential for hormonal regulation and neurotransmitter synthesis |
| Processed / fast food | Promotes inflammation and disrupts insulin sensitivity |
| Low fruit & vegetable intake | Reduces antioxidants and micronutrients |

**Protective factors:** Balanced diet · adequate sleep · sufficient fruit/vegetable consumption

---

## 🔑 Top Symptom Predictors of PMS Severity

- **Emotional:** Depression, Mood Swings, Stress, Anxiety
- **Physical:** Abdominal Cramps, Fatigue, Sleep Disturbance, Bloating

This confirms the **multidimensional nature of PMS** — it is neither purely physical nor purely emotional.

---

## 🤖 Model Details

- **Algorithm:** Logistic Regression (scikit-learn)
- **Saved as:** `logreg_pms_model.pkl` (via `joblib`)
- **Target:** 4-class severity label derived from KMeans clustering (0–3)
- **Features:** 17 symptom severity scores + 2 cycle timing features

---

## 🚀 Running the Web App

### 1. Clone the repository
```bash
git clone https://github.com/your-username/PMS-SEVERITY-ANALYSIS.git
cd PMS-SEVERITY-ANALYSIS
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the app
```bash
streamlit run pms_predictor_app.py
```

> **Note:** `logreg_pms_model.pkl` must be in the **same folder** as `pms_predictor_app.py`. The app loads it automatically on startup — no upload required.

---

## 🖥️ App Features

- Rate **15 symptoms** on a **0–4 severity scale** (None · Mild · Moderate · Severe · Very Severe), split into Psychological and Physical categories
- Input **cycle timing** — days symptoms lasted and days before period they started
- Instant **PMS severity prediction** with a colour-coded result card
- **Confidence probability bar** (from `predict_proba`)
- Expandable **input summary table** showing exactly what was sent to the model

---

## 📦 Requirements

```
streamlit>=1.32.0
scikit-learn>=1.3.0
joblib>=1.3.0
pandas>=2.0.0
numpy>=1.24.0
```

---

## 📓 Notebook Pipeline

`notebooks/full_pms_prediction pipeline.ipynb` covers:

1. Data loading & exploratory data analysis (EDA)
2. Data cleaning, encoding & feature engineering
3. Unsupervised clustering — KMeans & GMM with PCA / t-SNE visualizations
4. Cluster comparison and selection
5. Supervised classification — Logistic Regression on cluster-derived labels
6. Lifestyle & dietary risk factor analysis using Random Forest
7. Feature importance analysis
8. Model export with `joblib`

---

## 📌 Key Conclusions

- KMeans clustering provided **clinically meaningful segmentation** of PMS profiles, outperforming GMM.
- Logistic Regression achieved **97.1% accuracy** with high interpretability.
- **Lifestyle and dietary factors** — particularly caffeine, stress, sleep, and micronutrient deficiencies — significantly influence PMS severity.
- Targeted interventions such as **reducing caffeine, improving sleep quality, and correcting nutritional deficiencies** may meaningfully reduce PMS severity.

---

## ⚠️ Disclaimer

This tool is for **informational and academic research purposes only**. It is not a substitute for professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare professional.