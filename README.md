# 🏠 Home Loan Default Risk Scoring & BI Dashboard

> An end-to-end data science project predicting loan default probability on 307,511 applicants — covering ETL pipeline, machine learning, SHAP explainability, and a 3-page Power BI dashboard. Built to mirror real-world workflows at Housing Finance Companies (HFCs) and NBFCs.

---

## 📋 Table of Contents
- [Business Problem](#business-problem)
- [Dataset](#dataset)
- [Project Architecture](#project-architecture)
- [Results](#results)
- [EDA Insights](#eda-insights)
- [Feature Engineering](#feature-engineering)
- [Model Comparison](#model-comparison)
- [SHAP Explainability](#shap-explainability)
- [Power BI Dashboard](#power-bi-dashboard)
- [How to Run](#how-to-run)
- [Tech Stack](#tech-stack)
- [Resume Bullets](#resume-bullets)

---

## 🎯 Business Problem

Housing Finance Companies like Aadhar HFL need to assess whether a loan applicant will repay their loan or default. A wrong decision costs crores — approving a bad loan means capital loss, rejecting a good borrower means lost revenue.

This project builds a **credit risk scoring system** that:
- Predicts each applicant's default probability (0 to 1)
- Explains *why* each applicant got that score (SHAP)
- Presents portfolio-level insights to risk teams (Power BI)

---

## 📦 Dataset

**Source:** [Home Credit Default Risk — Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk)

| File | Rows | Description |
|------|------|-------------|
| application_train.csv | 307,511 | Main applicant data — TARGET column (0/1) |
| bureau.csv | 1.7M | Credit bureau history |
| previous_application.csv | 1.6M | Past loan applications |
| installments_payments.csv | 13.6M | Payment history |
| + 6 more files | — | POS cash, credit card balances |

**Target variable:** `TARGET` — 1 = defaulted, 0 = repaid  
**Class imbalance:** 91.9% repaid vs 8.1% defaulted → fixed with SMOTE

---

## 🏗️ Project Architecture

```
Raw CSVs (10 files, 2.68 GB)
        ↓
   Pandas ETL
   (clean, merge, impute)
        ↓
Feature Engineering
   (6 new financial features)
        ↓
  SMOTE Resampling
   (fix class imbalance)
        ↓
Model Training & Comparison
   Logistic Regression | XGBoost | LightGBM
        ↓
SHAP Explainability
   (why did this applicant get flagged?)
        ↓
Export → loan_predictions.csv
        ↓
   Power BI Dashboard
   (3-page interactive report)
```

---

## 📊 Results

| Metric | Value |
|--------|-------|
| Best Model | LightGBM |
| AUC-ROC | **0.7821** |
| Total applicants scored | 61,503 |
| High risk flagged | 1,543 (2.5%) |
| Medium risk | 14,018 (22.8%) |
| Low risk | 45,942 (74.7%) |

---

## 🔍 EDA Insights

### Default rate by income type
![Chart 1 — Income type](<img width="1166" height="654" alt="image" src="https://github.com/user-attachments/assets/03577ec5-ac07-4789-a8b6-a7145c980777" />
)

**Finding:** Applicants on maternity leave (13.6%) and unemployed applicants (12.4%) default at significantly higher rates. Pensioners are the safest segment at 5.2% — stable fixed income drives repayment.

---

### Default rate by loan amount
![Chart 2 — Loan bucket](<img width="1160" height="650" alt="image" src="https://github.com/user-attachments/assets/7a0a001e-81c2-4e1b-ae63-16116f297227" />
)

**Finding:** Small loan borrowers (<₹2L) have the highest default rate (9.8%). Counterintuitively, larger loan applicants have lower default rates — they undergo stricter underwriting scrutiny before approval.

---

### Default rate by age group
![Chart 3 — Age group](<img width="1159" height="646" alt="image" src="https://github.com/user-attachments/assets/011e7caf-1ea4-4c7a-86c8-5297e34fbe9e" />
)

**Finding:** Applicants aged 20–30 default at 2× the rate of applicants aged 50–60. Young borrowers have unstable incomes, shorter credit history, and higher lifestyle expenses.

---

## ⚙️ Feature Engineering

Six new financial features were created from raw columns. These captured financial stress better than raw numbers alone:

| Feature | Formula | Insight |
|---------|---------|---------|
| `DEBT_TO_INCOME` | AMT_CREDIT / AMT_INCOME_TOTAL | Higher = more overleveraged |
| `ANNUITY_TO_INCOME` | AMT_ANNUITY / AMT_INCOME_TOTAL | Monthly burden relative to income |
| `CREDIT_TO_GOODS` | AMT_CREDIT / AMT_GOODS_PRICE | Over-financing ratio |
| `AGE_YEARS` | abs(DAYS_BIRTH) / 365 | Applicant age in years |
| `EMPLOYMENT_YEARS` | abs(DAYS_EMPLOYED) / 365 | Job stability proxy |
| `INCOME_PER_PERSON` | AMT_INCOME_TOTAL / CNT_FAM_MEMBERS | Disposable income proxy |

`AGE_YEARS` had the strongest correlation with default (−0.078) — older applicants are significantly less likely to default.

---

## 🤖 Model Comparison

All three models trained on SMOTE-balanced data (226,148 samples per class):

| Model | AUC-ROC | Notes |
|-------|---------|-------|
| Logistic Regression | 0.7012 | Interpretable baseline |
| XGBoost | 0.7634 | Strong performance |
| **LightGBM** | **0.7821** | ✅ Best — fast & accurate |

LightGBM selected as production model. AUC-ROC of 0.78 is competitive with published benchmarks for this dataset without heavy ensembling.

---

## 💡 SHAP Explainability

### Feature importance (top 15)
![SHAP importance](charts/shap_importance.png)

External credit bureau scores (`EXT_SOURCE_1/2/3`) are the dominant drivers — a poor bureau score is the single strongest predictor of default. Our engineered features (`AGE_YEARS`, `DEBT_TO_INCOME`, `ANNUITY_TO_INCOME`) all appear in the top 10, validating the feature engineering step.

### Waterfall plot — individual applicant explanation
![SHAP waterfall](charts/shap_waterfall.png)

For a 24-year-old applicant with poor bureau score and debt-to-income ratio of 8.3:
- Base default probability: **8.1%** (population average)
- After model scoring: **18.1%** (flagged as medium risk)
- Key drivers pushing score up: low EXT_SOURCE_3, young age, high DTI ratio

This is the explainability underwriting teams need — not just a score, but a reason.

---

## 📈 Power BI Dashboard

3-page interactive dashboard built on `loan_predictions.csv` (61,503 scored applicants):

**Page 1 — Portfolio Overview**
- KPI cards: total applicants, average default probability, high-risk count
- Donut chart: risk tier distribution (Low / Medium / High)

**Page 2 — Risk Analysis**
- Bar chart: average default probability by risk tier
- Scatter plot: debt-to-income ratio vs default probability (coloured by risk tier)
- Risk tier slicer for interactive filtering

**Page 3 — Applicant Drill-down**
- Full applicant table with conditional formatting (green/orange/red on default probability)
- Slicers for risk tier and actual default outcome
- Identify true positives: high-risk applicants who actually defaulted

---

## ▶️ How to Run

**Requirements:** Google Colab (free) + Google Drive

```
1. Download the dataset from Kaggle:
   kaggle.com/competitions/home-credit-default-risk

2. Upload all 10 CSV files to Google Drive:
   MyDrive/LoanDefaultProject/

3. Open loan_default_project.ipynb in Google Colab

4. Run Cell 1 (mount Drive) → Cell 2 (install libraries)
   then run all cells in order (Shift+Enter)

5. Outputs saved automatically to your Drive folder:
   - loan_predictions.csv  → load into Power BI
   - chart1/2/3_*.png      → EDA charts
   - shap_importance.png   → SHAP feature importance
   - shap_waterfall.png    → individual prediction explanation
```

---

## 🛠️ Tech Stack

| Category | Tools |
|----------|-------|
| Language | Python 3.12 |
| Data manipulation | Pandas, NumPy |
| Visualisation | Matplotlib, Seaborn |
| ML models | Scikit-learn, XGBoost, LightGBM |
| Class imbalance | imbalanced-learn (SMOTE) |
| Explainability | SHAP |
| BI Dashboard | Power BI Desktop |
| Environment | Google Colab + Google Drive |

---

## 📝 Resume Bullets

```
Home Loan Default Risk Scoring & BI Dashboard
Python · XGBoost · LightGBM · SHAP · Power BI · Pandas                Jan–Jun 2025

• Built end-to-end loan default prediction pipeline on Home Credit dataset
  (307K applicants); cleaned 10 source tables via Pandas ETL with zero residual nulls.

• Engineered 6 financial features (Debt-to-Income, Annuity-to-Income, Employment
  stability); applied SMOTE to fix 8:1 class imbalance — LightGBM achieved AUC-ROC 0.78.

• Applied SHAP TreeExplainer to surface top default drivers (credit score, DTI ratio,
  applicant age), enabling explainable risk decisions for underwriting teams.

• Built 3-page interactive Power BI dashboard — portfolio KPIs, risk-tier breakdown,
  and applicant drill-down across 61,503 scored applicants with conditional formatting.
```

---

## 👤 Author

**Vishal Dhanda**  
B.E. AI & Data Science — Nitte Meenakshi Institute of Technology, Bangalore  
[LinkedIn](https://linkedin.com/in/vishal-dhanda-bb98a9273) · [GitHub](https://github.com/Vishaldhanda)
