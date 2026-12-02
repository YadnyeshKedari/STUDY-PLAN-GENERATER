# Tkinter GUI: Student Study Plan ML Predictor (UCI loader fixed)
# Run: python student_study_plan_tk.py

import tkinter as tk
from tkinter import ttk, messagebox

import threading
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score, roc_auc_score
from sklearn.inspection import permutation_importance

# ----------------------------
# Robust UCI dataset loader
# ----------------------------
UCI_CSV_URLS = [
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00320/student-mat.csv",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00320/student-por.csv",
]
UCI_ZIP_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00320/student.zip"

def load_data():
    """
    Load the Student Performance dataset robustly:
    1) Try UCI's official Python loader (ucimlrepo id=320)
    2) Try direct CSVs from UCI archive
    3) Fallback: download ZIP and read CSVs inside
    4) If all fail, try local CSVs placed next to this script
    """
    # 1) UCI official loader
    try:
        from ucimlrepo import fetch_ucirepo  # pip install ucimlrepo
        ds = fetch_ucirepo(id=320)  # Student Performance
        X = ds.data.features
        y = ds.data.targets
        if isinstance(y, pd.DataFrame):
            if "G3" not in y.columns and y.shape[1] == 1:
                y = y.rename(columns={y.columns[0]: "G3"})
        else:
            y = pd.DataFrame({"G3": y})
        data = pd.concat([X.reset_index(drop=True), y.reset_index(drop=True)], axis=1)
        data = data.drop_duplicates().reset_index(drop=True)
        return data
    except Exception as e:
        print(f"[WARN] ucimlrepo failed: {e}")

    # 2) Direct CSVs from UCI archive
    try:
        mats = pd.read_csv(UCI_CSV_URLS[0], sep=";")
        pors = pd.read_csv(UCI_CSV_URLS[1], sep=";")
        return pd.concat([mats, pors], ignore_index=True).drop_duplicates().reset_index(drop=True)
    except Exception as e:
        print(f"[WARN] direct CSVs failed: {e}")

    # 3) Download ZIP then read inner CSVs
    try:
        import io, zipfile, requests
        r = requests.get(UCI_ZIP_URL, timeout=30)
        r.raise_for_status()
        z = zipfile.ZipFile(io.BytesIO(r.content))
        mats = pd.read_csv(z.open("student-mat.csv"), sep=";")
        pors = pd.read_csv(z.open("student-por.csv"), sep=";")
        return pd.concat([mats, pors], ignore_index=True).drop_duplicates().reset_index(drop=True)
    except Exception as e:
        print(f"[WARN] ZIP download failed: {e}")

    # 4) Local fallback
    try:
        mats = pd.read_csv("student-mat.csv", sep=";")
        pors = pd.read_csv("student-por.csv", sep=";")
        return pd.concat([mats, pors], ignore_index=True).drop_duplicates().reset_index(drop=True)
    except Exception as e:
        raise RuntimeError(
            "All dataset load methods failed. Check internet access or place "
            "'student-mat.csv' and 'student-por.csv' in the script folder."
        ) from e

# ----------------------------
# ML helpers
# ----------------------------
def split_features_targets(df):
    y_reg = df["G3"].astype(float)
    y_cls = (df["G3"] < 10).astype(int)  # 1 = at risk
    X = df.drop(columns=["G3"])
    return X, y_reg, y_cls

def build_pipelines(X):
    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
    num_cols = X.select_dtypes(exclude=["object"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("cats", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("nums", StandardScaler(with_mean=False), num_cols),
        ]
    )

    reg_model = RandomForestRegressor(
        n_estimators=300, random_state=42, n_jobs=-1, max_depth=None
    )
    cls_model = RandomForestClassifier(
        n_estimators=300, random_state=42, class_weight="balanced_subsample"
    )

    reg_pipe = Pipeline(steps=[("prep", preprocessor), ("model", reg_model)])
    cls_pipe = Pipeline(steps=[("prep", preprocessor), ("model", cls_model)])
    return reg_pipe, cls_pipe, preprocessor, cat_cols, num_cols

def train_and_eval(df):
    X, y_reg, y_cls = split_features_targets(df)
    reg_pipe, cls_pipe, preprocessor, cat_cols, num_cols = build_pipelines(X)

    X_train, X_test, y_reg_tr, y_reg_te = train_test_split(
        X, y_reg, test_size=0.2, random_state=42
    )
    # Keep the same split for classification targets
    _, _, y_cls_tr, y_cls_te = train_test_split(
        X, y_cls, test_size=0.2, random_state=42
    )

    reg_pipe.fit(X_train, y_reg_tr)
    cls_pipe.fit(X_train, y_cls_tr)

    # Evaluate
    y_reg_pred = reg_pipe.predict(X_test)
    reg_mae = mean_absolute_error(y_reg_te, y_reg_pred)
    reg_r2 = r2_score(y_reg_te, y_reg_pred)

    y_cls_proba = cls_pipe.predict_proba(X_test)[:, 1]
    y_cls_pred = (y_cls_proba >= 0.5).astype(int)
    cls_acc = accuracy_score(y_cls_te, y_cls_pred)
    try:
        cls_auc = roc_auc_score(y_cls_te, y_cls_proba)
    except Exception:
        cls_auc = float("nan")

    metrics = {
        "Regression MAE (G3)": reg_mae,
        "Regression R²": reg_r2,
        "Classification Acc": cls_acc,
        "Classification ROC-AUC": cls_auc,
    }
    return reg_pipe, cls_pipe, preprocessor, (cat_cols, num_cols), metrics, (X, y_reg, y_cls)

def generate_study_plan(user_row, reg_pred, risk_prob, cohort_df):
    tips = []

    if risk_prob >= 0.5:
        tips.append(("High risk of underperforming — act now.",
                     "Book a check-in with a counselor/teacher this week to set a recovery plan."))

    if reg_pred < max(float(user_row["G1"]), float(user_row["G2"])):
        tips.append(("Sharpen fundamentals with spaced review.",
                     "Schedule 3 × 45-minute review blocks per week; use active recall + mini practice tests."))

    if int(user_row["absences"]) > int(cohort_df["absences"].median()):
        tips.append(("Reduce absences.",
                     "Set a strict attendance goal for 4 weeks. Arrange notes from classmates when you must miss."))

    if int(user_row["studytime"]) <= 2:
        tips.append(("Increase weekly study time.",
                     "Move from ≤2 to ≥3 on the 1–4 scale; add two focused sessions (Pomodoro: 4×25min + 5min) weekly."))

    if int(user_row["failures"]) >= 1:
        tips.append(("Target weak units from past terms.",
                     "Pick 3 weak topics: 1 explainer video + 10 practice Qs + self-quiz each."))

    if int(user_row["Walc"]) >= 3 or int(user_row["Dalc"]) >= 3 or int(user_row["goout"]) >= 4:
        tips.append(("Reduce distractions on study days.",
                     "Commit to ‘zero social + alcohol’ Mon–Thu; reward yourself Fri after meeting goals."))

    if str(user_row["schoolsup"]).lower() == "no":
        tips.append(("Add extra academic support.",
                     "Book tutoring/office hours for the toughest subject weekly for the next month."))
    if str(user_row["famsup"]).lower() == "no":
        tips.append(("Engage family support.",
                     "Share your weekly plan with a family member; ask for a Sunday check-in."))

    if str(user_row["internet"]).lower() == "no":
        tips.append(("Secure access to study resources.",
                     "Use campus/library internet or pre-download offline materials."))

    if int(user_row["health"]) <= 2:
        tips.append(("Prioritize health and sleep.",
                     "Aim for 7–8h sleep, hydrate, and take a 10-min walk after long study blocks."))

    weekly = [
        "Mon/Wed: 45-min fundamentals + 10 practice Qs",
        "Tue/Thu: 45-min problem-solving on weakest topic",
        "Sun: 30-min retrospective — adjust plan; prep next week’s materials",
    ]
    return tips, weekly

# ----------------------------
# Tkinter App
# ----------------------------
class StudyPlanApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Student Study Plan — ML Predictor (Tkinter)")
        self.geometry("1100x760")

        # State
        self.data = None
        self.reg_pipe = None
        self.cls_pipe = None
        self.cat_cols = []
        self.num_cols = []
        self.X = None
        self.y_reg = None
        self.y_cls = None
        self.metrics = {}

        # Notebook (tabs)
        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True)

        self.tab_overview = ttk.Frame(self.nb)
        self.tab_predict = ttk.Frame(self.nb)
        self.tab_cohort = ttk.Frame(self.nb)

        self.nb.add(self.tab_overview, text="Overview")
        self.nb.add(self.tab_predict, text="Student Predictor")
        self.nb.add(self.tab_cohort, text="Cohort Explorer")

        # Build tabs
        self._build_overview_tab()
        self._build_predict_tab()
        self._build_cohort_tab()

        # Bottom status bar
        self.status = tk.StringVar(value="Ready.")
        ttk.Label(self, textvariable=self.status, anchor="w").pack(fill="x", side="bottom")

    # ---------- Overview ----------
    def _build_overview_tab(self):
        frm = self.tab_overview

        top = ttk.Frame(frm)
        top.pack(fill="x", pady=8, padx=8)

        ttk.Label(top, text="UCI Student Performance (Math + Portuguese)", font=("Segoe UI", 14, "bold")).pack(side="left")
        ttk.Button(top, text="Load & Train", command=self._load_and_train_async).pack(side="right")

        self.metrics_frame = ttk.LabelFrame(frm, text="Model Metrics")
        self.metrics_frame.pack(fill="x", padx=8, pady=8)

        self.metric_vars = {
            "mae": tk.StringVar(value="-"),
            "r2": tk.StringVar(value="-"),
            "acc": tk.StringVar(value="-"),
            "auc": tk.StringVar(value="-")
        }

        grid = ttk.Frame(self.metrics_frame)
        grid.pack(fill="x", padx=8, pady=8)

        ttk.Label(grid, text="MAE (G3):").grid(row=0, column=0, sticky="w")
        ttk.Label(grid, textvariable=self.metric_vars["mae"], foreground="#0A7").grid(row=0, column=1, sticky="w", padx=6)
        ttk.Label(grid, text="R²:").grid(row=0, column=2, sticky="w")
        ttk.Label(grid, textvariable=self.metric_vars["r2"], foreground="#0A7").grid(row=0, column=3, sticky="w", padx=6)
        ttk.Label(grid, text="Classification Acc:").grid(row=1, column=0, sticky="w")
        ttk.Label(grid, textvariable=self.metric_vars["acc"], foreground="#0A7").grid(row=1, column=1, sticky="w", padx=6)
        ttk.Label(grid, text="ROC-AUC:").grid(row=1, column=2, sticky="w")
        ttk.Label(grid, textvariable=self.metric_vars["auc"], foreground="#0A7").grid(row=1, column=3, sticky="w", padx=6)

        self.preview_frame = ttk.LabelFrame(frm, text="Dataset Preview (head)")
        self.preview_frame.pack(fill="both", expand=True, padx=8, pady=8)

        self.preview_tv = ttk.Treeview(self.preview_frame, columns=[], show="headings", height=14)
        self.preview_tv.pack(fill="both", expand=True, padx=6, pady=6)
        self._attach_treeview_scrollbars(self.preview_tv, self.preview_frame)

        ttk.Label(frm, text="Click 'Load & Train' to fetch data, train models, and enable the other tabs.",
                  foreground="#555").pack(padx=8, pady=(0,10), anchor="w")

    # ---------- Predictor ----------
    def _build_predict_tab(self):
        frm = self.tab_predict

        toolbar = ttk.Frame(frm)
        toolbar.pack(fill="x", padx=8, pady=8)
        ttk.Button(toolbar, text="Predict & Generate Plan", command=self._predict).pack(side="right")
        ttk.Label(toolbar, text="Enter a student profile below:", font=("Segoe UI", 12, "bold")).pack(side="left")

        # Split: left inputs, right outputs
        body = ttk.Frame(frm)
        body.pack(fill="both", expand=True, padx=8, pady=8)

        left = ttk.LabelFrame(body, text="Inputs")
        left.pack(side="left", fill="y", padx=(0,8))

        right = ttk.Frame(body)
        right.pack(side="left", fill="both", expand=True)

        # Numeric inputs
        self.inputs = {}
        def add_spin(label, from_, to_, init, step=1):
            row = ttk.Frame(left)
            row.pack(fill="x", padx=8, pady=2)
            ttk.Label(row, text=label, width=28, anchor="w").pack(side="left")
            var = tk.IntVar(value=init)
            sp = ttk.Spinbox(row, from_=from_, to=to_, increment=step, textvariable=var, width=8)
            sp.pack(side="left")
            self.inputs[label] = var

        add_spin("Age", 15, 22, 18)
        add_spin("Absences", 0, 75, 5)
        add_spin("Study Time (1–4)", 1, 4, 2)
        add_spin("Past Failures (0–4)", 0, 4, 0)
        add_spin("G1 (0–20)", 0, 20, 10)
        add_spin("G2 (0–20)", 0, 20, 10)
        add_spin("Family Relation (1–5)", 1, 5, 3)
        add_spin("Going Out (1–5)", 1, 5, 3)
        add_spin("Workday Alcohol (1–5)", 1, 5, 1)
        add_spin("Weekend Alcohol (1–5)", 1, 5, 2)
        add_spin("Health (1–5)", 1, 5, 3)

        self.cats = {}
        self.cat_order = [
            ("school","School"), ("sex","Sex"), ("address","Address"),
            ("famsize","Family Size"), ("Pstatus","Parent Cohabitation"),
            ("Mjob","Mother's Job"), ("Fjob","Father's Job"), ("reason","Reason"),
            ("guardian","Guardian"),
            ("schoolsup","Extra Educational Support"), ("famsup","Family Educational Support"),
            ("paid","Extra Paid Classes"), ("activities","Extra-curricular Activities"),
            ("higher","Wants Higher Education"), ("internet","Internet at Home"),
            ("romantic","In a Romantic Relationship"), ("nursery","Attended Nursery"),
        ]
        self.cat_widgets = {}

        self.cat_frame = ttk.LabelFrame(left, text="Categorical")
        self.cat_frame.pack(fill="x", padx=8, pady=(8,8))

        # Right side: outputs
        out_top = ttk.LabelFrame(right, text="Predictions")
        out_top.pack(fill="x", padx=8, pady=(0,8))
        self.pred_grade_var = tk.StringVar(value="—")
        self.pred_risk_var = tk.StringVar(value="—")
        pred_grid = ttk.Frame(out_top); pred_grid.pack(padx=8, pady=8, fill="x")
        ttk.Label(pred_grid, text="Predicted Final Grade (G3):").grid(row=0, column=0, sticky="w")
        ttk.Label(pred_grid, textvariable=self.pred_grade_var, foreground="#06A").grid(row=0, column=1, sticky="w", padx=6)
        ttk.Label(pred_grid, text="Risk of Underperforming (G3<10):").grid(row=1, column=0, sticky="w")
        ttk.Label(pred_grid, textvariable=self.pred_risk_var, foreground="#A60").grid(row=1, column=1, sticky="w", padx=6)

        self.plan_frame = ttk.LabelFrame(right, text="Personalized Study Plan")
        self.plan_frame.pack(fill="both", expand=True, padx=8, pady=8)

        self.plan_text = tk.Text(self.plan_frame, height=18, wrap="word")
        self.plan_text.pack(fill="both", expand=True, padx=6, pady=6)

        ttk.Label(right, text="Tip: train models in the Overview tab first.",
                  foreground="#555").pack(anchor="w", padx=10)

    # ---------- Cohort ----------
    def _build_cohort_tab(self):
        frm = self.tab_cohort

        top = ttk.Frame(frm); top.pack(fill="x", padx=8, pady=8)
        ttk.Label(top, text="Top Features (Permutation Importance on regression)", font=("Segoe UI", 12, "bold")).pack(side="left")
        ttk.Button(top, text="Compute Importance", command=self._compute_importance).pack(side="right")

        body = ttk.Frame(frm); body.pack(fill="both", expand=True, padx=8, pady=8)

        left = ttk.LabelFrame(body, text="Top 20 Features")
        left.pack(side="left", fill="both", expand=True, padx=(0,8))

        self.imp_tv = ttk.Treeview(left, columns=["Feature","Importance"], show="headings", height=22)
        self.imp_tv.heading("Feature", text="Feature")
        self.imp_tv.heading("Importance", text="Importance (mean)")
        self.imp_tv.column("Feature", width=420, anchor="w")
        self.imp_tv.column("Importance", width=120, anchor="e")
        self.imp_tv.pack(fill="both", expand=True, padx=6, pady=6)
        self._attach_treeview_scrollbars(self.imp_tv, left)

        right = ttk.LabelFrame(body, text="Cohort Distributions (describe)")
        right.pack(side="left", fill="both", expand=True)

        sel_row = ttk.Frame(right); sel_row.pack(fill="x", padx=8, pady=(6,4))
        ttk.Label(sel_row, text="Select feature:").pack(side="left")
        self.cohort_feature = tk.StringVar(value="G1")
        self.cohort_combo = ttk.Combobox(sel_row, textvariable=self.cohort_feature, state="readonly",
                                         values=["G1","G2","studytime","absences","failures","goout","Walc","Dalc","health"])
        self.cohort_combo.pack(side="left", padx=6)
        ttk.Button(sel_row, text="Show Stats", command=self._show_cohort_stats).pack(side="left", padx=6)

        self.stats_text = tk.Text(right, height=22, wrap="none")
        self.stats_text.pack(fill="both", expand=True, padx=6, pady=6)

    # ---------- Utilities ----------
    def _attach_treeview_scrollbars(self, tv, parent):
        vsb = ttk.Scrollbar(parent, orient="vertical", command=tv.yview)
        hsb = ttk.Scrollbar(parent, orient="horizontal", command=tv.xview)
        tv.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        vsb.pack(side="right", fill="y")
        hsb.pack(side="bottom", fill="x")

    def _load_and_train_async(self):
        t = threading.Thread(target=self._load_and_train, daemon=True)
        t.start()

    def _load_and_train(self):
        try:
            self._set_status("Loading dataset...")
            data = load_data()
            self.data = data

            # Show preview
            self._populate_preview(data)

            self._set_status("Training models...")
            reg_pipe, cls_pipe, preproc, (cat_cols, num_cols), metrics, (X, y_reg, y_cls) = train_and_eval(data)
            self.reg_pipe, self.cls_pipe = reg_pipe, cls_pipe
            self.cat_cols, self.num_cols = cat_cols, num_cols
            self.metrics = metrics
            self.X, self.y_reg, self.y_cls = X, y_reg, y_cls

            # Update metrics widgets
            self.metric_vars["mae"].set(f"{metrics['Regression MAE (G3)']:.2f}")
            self.metric_vars["r2"].set(f"{metrics['Regression R²']:.2f}")
            self.metric_vars["acc"].set(f"{metrics['Classification Acc']:.2f}")
            if np.isnan(metrics["Classification ROC-AUC"]):
                self.metric_vars["auc"].set("N/A")
            else:
                self.metric_vars["auc"].set(f"{metrics['Classification ROC-AUC']:.2f}")

            # Populate categorical combos with dataset values
            self._populate_categorical_widgets()

            self._set_status("Models trained. You can now use the other tabs.")
            messagebox.showinfo("Success", "Data loaded and models trained!")
        except Exception as e:
            self._set_status("Error.")
            messagebox.showerror("Error", str(e))

    def _populate_preview(self, df, limit=40):
        # Build a simple preview table
        if hasattr(self, "preview_tv"):
            self.preview_tv.delete(*self.preview_tv.get_children())
            cols = df.columns.tolist()
            self.preview_tv["columns"] = cols
            for c in cols:
                self.preview_tv.heading(c, text=c)
                self.preview_tv.column(c, width=110, anchor="w")
            for _, row in df.head(limit).iterrows():
                vals = [row[c] for c in cols]
                self.preview_tv.insert("", "end", values=vals)

    def _populate_categorical_widgets(self):
        # Clear old widgets
        for child in self.cat_frame.winfo_children():
            child.destroy()
        self.cats = {}
        self.cat_widgets = {}

        if self.data is None:
            return

        def add_combo(varname, label):
            row = ttk.Frame(self.cat_frame)
            row.pack(fill="x", padx=8, pady=2)
            ttk.Label(row, text=label, width=28, anchor="w").pack(side="left")
            vals = sorted(self.data[varname].dropna().unique().tolist())
            var = tk.StringVar(value=vals[0] if vals else "")
            cb = ttk.Combobox(row, values=vals, textvariable=var, state="readonly", width=22)
            cb.pack(side="left")
            self.cats[varname] = var
            self.cat_widgets[varname] = cb

        for vname, label in self.cat_order:
            add_combo(vname, label)

    def _predict(self):
        if any(x is None for x in [self.data, self.reg_pipe, self.cls_pipe]):
            messagebox.showwarning("Not ready", "Please Load & Train first (Overview tab).")
            return

        # Construct single-row DataFrame aligned with original columns (except G3)
        example = self.data.drop(columns=["G3"]).iloc[[0]].copy()
        # Numeric map
        mapping = {
            "age": self.inputs["Age"].get(),
            "absences": self.inputs["Absences"].get(),
            "studytime": self.inputs["Study Time (1–4)"].get(),
            "failures": self.inputs["Past Failures (0–4)"].get(),
            "G1": self.inputs["G1 (0–20)"].get(),
            "G2": self.inputs["G2 (0–20)"].get(),
            "famrel": self.inputs["Family Relation (1–5)"].get(),
            "goout": self.inputs["Going Out (1–5)"].get(),
            "Dalc": self.inputs["Workday Alcohol (1–5)"].get(),
            "Walc": self.inputs["Weekend Alcohol (1–5)"].get(),
            "health": self.inputs["Health (1–5)"].get(),
        }
        for k, v in mapping.items():
            example[k] = v

        # Categoricals
        for vname, _ in self.cat_order:
            if vname in self.cats:
                example[vname] = self.cats[vname].get()
            else:
                if example[vname].dtype == "O":
                    example[vname] = self.data[vname].mode().iloc[0]
                else:
                    example[vname] = self.data[vname].median()

        # Predict
        reg_pred = float(self.reg_pipe.predict(example)[0])
        risk_prob = float(self.cls_pipe.predict_proba(example)[0, 1])

        self.pred_grade_var.set(f"{reg_pred:.1f} / 20")
        self.pred_risk_var.set(f"{risk_prob*100:.1f}%")

        # Plan
        tips, weekly = generate_study_plan(example.iloc[0], reg_pred, risk_prob, self.data)
        self.plan_text.delete("1.0", "end")
        if tips:
            for title, action in tips:
                self.plan_text.insert("end", f"• {title} — {action}\n")
        else:
            self.plan_text.insert("end", "• Keep doing what works — maintain consistency; increase problem difficulty.\n")
        self.plan_text.insert("end", "\nSuggested Weekly Routine:\n")
        for item in weekly:
            self.plan_text.insert("end", f"- {item}\n")

    def _compute_importance(self):
        if any(x is None for x in [self.data, self.reg_pipe]):
            messagebox.showwarning("Not ready", "Please Load & Train first (Overview tab).")
            return
        try:
            self._set_status("Computing permutation importance...")
            rng = np.random.default_rng(42)
            n = min(300, len(self.X))
            idx = rng.choice(len(self.X), size=n, replace=False)
            X_sample = self.X.iloc[idx]
            y_sample = self.y_reg.iloc[idx]

            pi = permutation_importance(self.reg_pipe, X_sample, y_sample, n_repeats=5, random_state=42)

            # Build feature names (OneHot + numeric)
            prep = self.reg_pipe.named_steps["prep"]
            ohe = prep.named_transformers_["cats"]
            cat_feature_names = ohe.get_feature_names_out(self.cat_cols)
            feat_names = list(cat_feature_names) + self.num_cols

            s = pd.Series(pi.importances_mean, index=feat_names).sort_values(ascending=False).head(20)

            self.imp_tv.delete(*self.imp_tv.get_children())
            for feat, imp in s.items():
                self.imp_tv.insert("", "end", values=[feat, f"{imp:.6f}"])
            self._set_status("Done.")
        except Exception as e:
            self._set_status("Error.")
            messagebox.showerror("Importance Error", str(e))

    def _show_cohort_stats(self):
        if self.data is None:
            messagebox.showwarning("Not ready", "Please Load & Train first (Overview tab).")
            return
        col = self.cohort_feature.get()
        if col not in self.data.columns:
            messagebox.showwarning("Invalid", f"Feature '{col}' not in dataset.")
            return
        desc = self.data[[col]].describe().to_string()
        self.stats_text.delete("1.0", "end")
        self.stats_text.insert("end", desc)

    def _set_status(self, text):
        self.status.set(text)
        self.update_idletasks()

# ----------------------------
# Entry
# ----------------------------
if __name__ == "__main__":
    app = StudyPlanApp()
    app.mainloop()
