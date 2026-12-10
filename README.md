# Predict Students' Dropout and Academic Success

- **Student Name:** Ece Yakali
- **Student Number:** `[Update with your Student Number]`
- **Live Streamlit App:** `[Update with your Streamlit Community Cloud URL after deployment]`
- **GitHub Repository:** https://github.com/ecemyakali/students-dropout-ve-academic-success

---

## Project Overview

This interactive Streamlit application implements an end-to-end, leakage-free multi-class classification workflow for predicting higher education student outcomes (**`Dropout`**, **`Enrolled`**, or **`Graduate`**). Early identification of students at risk of dropping out enables universities, academic advisors, and student support services to provide timely academic, financial, and personal interventions.

### Application Structure (6 Tabs)
1. **Data Overview:** Problem statement, dataset metadata, UCI source link, `df.shape`, `dtypes`, `df.describe()`, and `Target` class distribution.
2. **Data Visualization:** Interactive box plots, histograms, and scatter plots comparing student classes with concise analytical interpretations.
3. **Data Pre-processing:** Data integrity checks (missing values, duplicates, column header sanitization), one-hot encoding of nominal categories, training-set correlation heatmap, scale check, and data leakage prevention notes.
4. **Feature Importance & Selection:** Training-set-only Random Forest feature importance ranking, sorted table and bar chart, domain interpretation, and justification for feature selection / PCA decisions.
5. **Classification Model:** Stratified 80/20 train/test split (`random_state=42`), leakage-free `scikit-learn` `Pipeline` (`ColumnTransformer` + `RandomForestClassifier`), test set accuracy, error rate (`1 - accuracy`), confusion matrix, and classification report.
6. **Make a Prediction:** Interactive `st.form` matching all 36 predictive features, running the exact trained pipeline to display the predicted class and class probabilities alongside model reliability metrics.

---

## Dataset Description

- **Dataset Name:** Predict Students' Dropout and Academic Success
- **Source:** [UCI Machine Learning Repository (Dataset ID 697)](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success)
- **File:** `data.csv` (semicolon-delimited, `sep=";"`)
- **Size:** 4,424 student records × 37 columns (36 predictive features + 1 target column `Target`; 0 missing values)
- **Target Variable (`Target`):**
  - `Graduate`: 2,209 students (49.93%)
  - `Dropout`: 1,421 students (32.12%)
  - `Enrolled`: 794 students (17.95%)

Each row represents an individual undergraduate student enrolled in a higher education institution in Portugal, combining demographic, socio-economic, admission, macroeconomic, and 1st/2nd semester academic performance attributes.

---

## Local Run Instructions

1. **Clone the repository:**
   ```bash
   git clone https://github.com/ecemyakali/students-dropout-ve-academic-success.git
   cd students-dropout-ve-academic-success
   ```

2. **Create and activate a virtual environment (recommended):**
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .\.venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Streamlit app:**
   ```bash
   streamlit run app.py
   ```
   Then open the local URL printed in the terminal (typically `http://localhost:8501`).

---

## References

1. Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021). *Predict Students' Dropout and Academic Success* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5MC89
2. Martins, M. V., Tolledo, D., Machado, J., Baptista, L. M., & Realinho, V. (2021). Early prediction of student's performance in higher education: A case study. *Trends and Applications in Information Systems and Technologies*, 166–175. Springer.
3. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830. https://scikit-learn.org/
4. Streamlit Documentation. https://docs.streamlit.io/

---

## AI Use Statement

AI coding assistance was used during the development of this project to help structure the 6-tab Streamlit application, draft visualization and `scikit-learn` pipeline boilerplate, and organize documentation. All code, data pre-processing steps, data-leakage safeguards, statistical interpretations, and local execution tests were manually reviewed, executed, and verified by the student to ensure accuracy and alignment with course requirements.
