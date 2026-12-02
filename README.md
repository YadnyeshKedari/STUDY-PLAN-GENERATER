# Student Performance Predictor & Personalized Study Planner

A machine learning desktop application built with **Python**, **scikit-learn**, and **Tkinter** that predicts student final grades (`G3`), identifies academic underperformance risk (`G3 < 10`), and generates personalized study recommendations and weekly routines based on student behavioral and academic data.

---

## Features

- **Robust Data Ingestion**: Automatically fetches the [UCI Student Performance Dataset](https://archive.ics.uci.edu/dataset/320/student+performance) via `ucimlrepo`, direct UCI CSV endpoints, ZIP archive fallback, or local CSV files (`student-mat.csv`, `student-por.csv`).
- **Dual ML Pipeline**:
  - **Regression (`RandomForestRegressor`)**: Predicts final course grade (`G3` on a `0–20` scale) and reports **MAE** and **$R^2$**.
  - **Classification (`RandomForestClassifier`)**: Estimates probability of academic underperformance (`G3 < 10`) using balanced subsampling and reports **Accuracy** and **ROC-AUC**.
- **Personalized Study Plan Generator**: Evaluates predicted grades, risk scores, past grades (`G1`, `G2`), study time, absences, past failures, lifestyle habits, and support systems against cohort medians to produce actionable study tips and a structured weekly schedule.
- **Cohort & Feature Explorer**: Computes **permutation feature importance** across encoded categorical and scaled numerical features and provides descriptive statistics for key student attributes.

---

## Tech Stack

- **Language**: Python 3.9+
- **Machine Learning & Data**: `scikit-learn`, `pandas`, `numpy`
- **GUI**: `tkinter` (`ttk`)
- **Dataset Source**: `ucimlrepo` / UCI Machine Learning Repository (Dataset ID: `320`)

---

## Project Structure

```text
├── student.py          # Main Tkinter GUI, ML pipelines, and study plan generator
├── student-mat.csv     # Math course dataset (local fallback)
├── student-por.csv     # Portuguese course dataset (local fallback)
├── student.txt         # Dataset attribute dictionary and metadata
├── student-merge.R     # Reference R script for merging overlapping student records
├── requirements.txt    # Python dependencies
└── README.md           # Project documentation
```

---

## Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/YadnyeshKedari/STUDY-PLAN-GENERATER.git
cd student-STUDY PLAN GENERATER
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```
*(Note: `tkinter` comes pre-installed with most standard Python distributions on Windows and macOS. On Ubuntu/Debian, install it via `sudo apt-get install python3-tk`.)*

### 3. Run the Application
```bash
python student.py
```

---

## How to Use

1. **Overview Tab**: Click **Load & Train** to fetch the dataset, inspect the data preview, and train both Random Forest models.
2. **Student Predictor Tab**: Adjust student attributes (age, absences, study time, past failures, `G1`/`G2` grades, lifestyle, and support indicators) and click **Predict & Generate Plan** to view the predicted grade, risk percentage, and customized study plan.
3. **Cohort Explorer Tab**: Click **Compute Importance** to inspect the top 20 predictive features, or select any feature to view cohort summary statistics.

---

## Author

**Yadnyesh Kedari**  
- GitHub: [github.com/your-username](https://github.com/Yadnyeshkedari)  
