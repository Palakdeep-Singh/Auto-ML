"""
AutoML engine -- an honest, leak-free training core.

Principles
----------
1. Split FIRST. Every fitted step (imputer, scaler, encoder, tuning) is fitted
   on the training rows only and lives inside the sklearn Pipeline.
2. Models are compared / tuned with cross-validation on the TRAIN rows. The
   test set is scored once per model for reporting and never used to choose.
3. Nothing fails silently. A failing model is reported with its error message;
   a bad manual parameter raises a clear error instead of being skipped.
4. Diagnostics (over/underfitting, variance, baseline, leakage hints, learning
   curve, permutation importance) are computed from real numbers.
"""
from __future__ import annotations

import os
import time
import warnings

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype, is_bool_dtype, is_datetime64_any_dtype
from scipy.stats import loguniform, randint, uniform
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    mean_absolute_error, mean_squared_error, precision_score, r2_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import (
    KFold, ParameterSampler, StratifiedKFold, cross_validate,
    learning_curve, train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .models_registry import MODEL_REGISTRY

SEED = 42
TEST_SIZE = 0.2

# models whose behaviour depends on feature scale
SCALE_SENSITIVE = {
    "linear_regression", "ridge", "lasso", "logistic_regression",
    "svr", "svm", "knn_regressor", "knn_classifier",
}
# very slow on big data (quadratic) -> fitted on a capped sample, disclosed
QUADRATIC = {"svr", "svm"}
QUADRATIC_CAP = 20000
SEARCH_ROW_CAP = {"svr": 4000, "svm": 4000, "knn_regressor": 15000, "knn_classifier": 15000}
DEFAULT_SEARCH_ROWS = 25000


class Cancelled(Exception):
    pass


def _jobs():
    """Parallel workers for CV. Small hosts (Render free: 512 MB) must not fork a process per core."""
    env = os.environ.get("N_JOBS")
    if env:
        return int(env)
    if os.environ.get("RENDER"):
        return 1
    return max(1, min(4, os.cpu_count() or 1))


# --------------------------------------------------------------------------
# Task inference + data preparation (no fitted transforms -> no leakage)
# --------------------------------------------------------------------------
def infer_task(y: pd.Series, override: str | None = None) -> str:
    if override in ("classification", "regression"):
        return override
    if not is_numeric_dtype(y) or is_bool_dtype(y):
        return "classification"
    vals = y.dropna()
    nun = vals.nunique()
    is_int_like = bool(np.all(np.isclose(vals, np.round(vals))))
    if is_int_like and nun <= 10:
        return "classification"
    return "regression"


def _numeric_like(s: pd.Series) -> pd.Series | None:
    conv = pd.to_numeric(s, errors="coerce")
    ok = conv.notna().sum() / max(1, s.notna().sum())
    return conv if ok >= 0.95 else None


def prepare_features(df: pd.DataFrame, target: str, task_override: str | None = None):
    """Row-wise, non-fitted cleaning. Returns X, y, task, notes(list), dropped(dict)."""
    notes, dropped = [], {}
    d = df.copy()
    n0 = len(d)
    d = d[d[target].notna()]
    if len(d) < n0:
        notes.append(f"Dropped {n0 - len(d)} rows with a missing target.")
    y = d[target]
    X = d.drop(columns=[target])
    task = infer_task(y, task_override)
    if task == "regression":
        yn = pd.to_numeric(y, errors="coerce")
        keep = yn.notna()
        if (~keep).any():
            notes.append(f"Dropped {int((~keep).sum())} rows where the target is not numeric.")
        y, X = yn[keep], X[keep]
    else:
        if is_bool_dtype(y):
            y = y.astype(int)
        elif is_numeric_dtype(y) and np.all(np.isclose(y, np.round(y))):
            y = y.round().astype(int)
        else:
            y = y.astype(str)

    n = len(X)
    for col in list(X.columns):
        s = X[col]
        reason = None
        if is_bool_dtype(s):
            X[col] = s.astype(float)
            continue
        if is_numeric_dtype(s):
            if s.nunique(dropna=True) <= 1:
                reason = "constant"
            elif s.isna().mean() > 0.6:
                reason = ">60% missing"
        else:
            conv = _numeric_like(s)
            if conv is not None:
                X[col] = conv
                s = conv
                if s.nunique(dropna=True) <= 1:
                    reason = "constant"
            else:
                s = s.astype(object).where(s.notna(), np.nan)
                nun = s.nunique(dropna=True)
                if nun <= 1:
                    reason = "constant"
                elif s.isna().mean() > 0.6:
                    reason = ">60% missing"
                elif n > 50 and nun / max(1, s.notna().sum()) > 0.9:
                    reason = "identifier / free text (almost every value unique)"
                else:
                    parsed = None
                    if s.dropna().astype(str).str.len().median() >= 8:
                        try:
                            parsed = pd.to_datetime(s, errors="coerce")
                        except Exception:
                            parsed = None
                    if parsed is not None and parsed.notna().mean() >= 0.95:
                        X[col + "_year"] = parsed.dt.year
                        X[col + "_month"] = parsed.dt.month
                        X[col + "_dayofweek"] = parsed.dt.dayofweek
                        reason = "date -> expanded to year/month/dayofweek"
                    else:
                        X[col] = s.astype(str).where(s.notna(), np.nan)
        if reason:
            dropped[col] = reason
            X = X.drop(columns=[col])
    # name-based id columns that are unique integers
    for col in list(X.columns):
        if is_numeric_dtype(X[col]) and col.lower() in ("id", "index", "row", "idx") \
                and X[col].nunique() == len(X):
            dropped[col] = "row identifier"
            X = X.drop(columns=[col])
    if X.shape[1] == 0:
        raise ValueError("No usable feature columns remain after cleaning.")
    return X, y, task, notes, dropped


def make_split(X, y, task):
    """Single fixed hold-out split. Returns train/test indices (positional)."""
    idx = np.arange(len(X))
    stratify = None
    stratified = False
    if task == "classification":
        vc = y.value_counts()
        if vc.min() >= 2 and len(vc) > 1:
            stratify, stratified = y, True
    tr, te = train_test_split(idx, test_size=TEST_SIZE, random_state=SEED, stratify=stratify)
    return tr, te, stratified


# --------------------------------------------------------------------------
# Pipeline construction
# --------------------------------------------------------------------------
def column_types(X: pd.DataFrame):
    num = [c for c in X.columns if is_numeric_dtype(X[c])]
    cat = [c for c in X.columns if c not in num]
    return num, cat


def build_preprocessor(X: pd.DataFrame, model_key: str) -> ColumnTransformer:
    num, cat = column_types(X)
    transformers = []
    if num:
        steps = [("impute", SimpleImputer(strategy="median"))]
        if model_key in SCALE_SENSITIVE:
            steps.append(("scale", StandardScaler()))
        transformers.append(("num", Pipeline(steps), num))
    if cat:
        transformers.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                     min_frequency=0.01, sparse_output=False)),
        ]), cat))
    return ColumnTransformer(transformers, remainder="drop")


def registry_entry(task, model_key):
    return MODEL_REGISTRY[task][model_key]


def build_pipeline(task, model_key, X, estimator_params=None):
    cls = registry_entry(task, model_key)["model"]
    kw = dict(estimator_params or {})
    est = cls()
    valid = est.get_params().keys()
    for k in kw:
        if k not in valid:
            raise ValueError(f"'{k}' is not a parameter of {cls.__name__}.")
    if "random_state" in valid and "random_state" not in kw:
        kw["random_state"] = SEED
    est = cls(**kw)
    return Pipeline([("prep", build_preprocessor(X, model_key)), ("model", est)])


# --------------------------------------------------------------------------
# Manual parameters: strict parsing + validation
# --------------------------------------------------------------------------
def _coerce(value, spec):
    kind = spec.get("kind")
    if isinstance(value, str):
        v = value.strip()
        if v.lower() in ("none", "null", ""):
            return None
        value = v
    if value is None:
        return None
    if kind == "int":
        return int(float(value))
    if kind == "float":
        return float(value)
    if kind == "bool":
        if isinstance(value, str):
            if value.lower() in ("true", "1"):
                return True
            if value.lower() in ("false", "0"):
                return False
            raise ValueError("must be true or false")
        return bool(value)
    for c in spec.get("choices", []):
        if str(c) == str(value):
            return c
    raise ValueError(f"must be one of {spec.get('choices')}")


def parse_manual_params(task, model_key, raw: dict):
    """raw: {param_name: value} -> validated estimator kwargs. Raises on anything invalid."""
    specs = {s["name"]: s for s in param_specs(task, model_key)}
    out = {}
    for name, value in raw.items():
        if name not in specs:
            raise ValueError(f"Unknown parameter '{name}' for {model_key}.")
        try:
            out[name] = _coerce(value, specs[name])
        except Exception as e:
            raise ValueError(f"Invalid value for {name}: {value!r} ({e})")
    return out


def param_specs(task, model_key):
    """UI specs for a model's parameters. Defaults come from the REAL estimator
    (not from the first item of a choice list), so 'untouched' == sklearn default."""
    entry = registry_entry(task, model_key)
    defaults = entry["model"]().get_params()
    out = []
    for full, cfg in entry.get("params", {}).items():
        name = full.replace("model__", "")
        if name not in defaults or defaults[name] == "deprecated":
            continue          # e.g. LogisticRegression.penalty is deprecated in scikit-learn 1.8
        d = defaults[name]
        spec = {"name": name, "default": d}
        if isinstance(cfg, list):
            choices = list(cfg)
        elif isinstance(cfg, dict) and cfg.get("type") in ("int", "float"):
            spec.update(kind=cfg["type"], min=cfg.get("min"), max=cfg.get("max"), step=cfg.get("step"))
            out.append(spec)
            continue
        else:
            choices = list(cfg.get("values") or cfg.get("options") or [])
        if set(map(str, choices)) <= {"True", "False"}:
            spec["kind"] = "bool"
            choices = [True, False]
        else:
            spec["kind"] = "choice"
            if d not in choices:
                choices.append(d)
        spec["choices"] = choices
        out.append(spec)
    return out


# --------------------------------------------------------------------------
# Auto-tuning search spaces
# --------------------------------------------------------------------------
def search_space(model_key):
    s = {
        "ridge": {"alpha": loguniform(1e-3, 1e3)},
        "lasso": {"alpha": loguniform(1e-4, 10), "max_iter": [20000]},
        "logistic_regression": {"C": loguniform(1e-3, 1e2), "class_weight": [None, "balanced"],
                                "max_iter": [3000]},
        "random_forest_regressor": {"n_estimators": randint(100, 400), "max_depth": [None, 5, 10, 20],
                                    "min_samples_split": randint(2, 20), "min_samples_leaf": randint(1, 10),
                                    "max_features": ["sqrt", 0.5, 1.0]},
        "gradient_boosting_regressor": {"n_estimators": randint(100, 400), "learning_rate": loguniform(0.01, 0.3),
                                        "max_depth": randint(2, 6), "subsample": uniform(0.6, 0.4),
                                        "min_samples_leaf": randint(1, 10)},
        "svr": {"C": loguniform(0.1, 100), "epsilon": loguniform(1e-3, 1), "gamma": ["scale", "auto"]},
        "knn_regressor": {"n_neighbors": randint(3, 30), "weights": ["uniform", "distance"], "p": [1, 2]},
        "adaboost_regressor": {"n_estimators": randint(50, 300), "learning_rate": loguniform(0.01, 1.5)},
    }
    s["random_forest_classifier"] = dict(s["random_forest_regressor"])
    s["gradient_boosting_classifier"] = dict(s["gradient_boosting_regressor"])
    s["svm"] = {"C": loguniform(0.1, 100), "gamma": ["scale", "auto"]}
    s["knn_classifier"] = dict(s["knn_regressor"])
    s["adaboost_classifier"] = dict(s["adaboost_regressor"])
    return {f"model__{k}": v for k, v in s.get(model_key, {}).items()}


def n_search_iter(model_key, n_rows):
    base = {"ridge": 20, "lasso": 20, "logistic_regression": 20}.get(model_key, 12)
    if n_rows > 50000:
        base = max(6, base // 2)
    return base


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def primary_metric(task, y_train):
    if task == "regression":
        return "r2", "r2"
    share = y_train.value_counts(normalize=True).iloc[0]
    if share > 0.6:
        return "balanced_accuracy", "balanced_accuracy"
    return "accuracy", "accuracy"


def _scores_for_auc(pipe, X):
    try:
        if hasattr(pipe, "predict_proba"):
            return pipe.predict_proba(X)
        return pipe.decision_function(X)
    except Exception:
        return None


def metric_value(name, y_true, y_pred):
    if name == "r2":
        return float(r2_score(y_true, y_pred))
    if name == "accuracy":
        return float(accuracy_score(y_true, y_pred))
    return float(balanced_accuracy_score(y_true, y_pred))


def full_metrics(task, pipe, X, y):
    pred = pipe.predict(X)
    if task == "regression":
        mse = mean_squared_error(y, pred)
        return {"r2": float(r2_score(y, pred)), "rmse": float(np.sqrt(mse)),
                "mae": float(mean_absolute_error(y, pred)), "mse": float(mse)}
    m = {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y, pred, average="weighted", zero_division=0)),
        "f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
    }
    classes = pipe.classes_ if hasattr(pipe, "classes_") else np.unique(y)
    if len(classes) == 2 and y.nunique() == 2:
        sc = _scores_for_auc(pipe, X)
        if sc is not None:
            try:
                sc = sc[:, 1] if sc.ndim == 2 else sc
                m["roc_auc"] = float(roc_auc_score(y, sc))
            except Exception:
                pass
    return m


def bootstrap_ci(name, y_true, y_pred, n=300):
    rng = np.random.default_rng(SEED)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y_true), len(y_true))
        try:
            vals.append(metric_value(name, y_true[i], y_pred[i]))
        except Exception:
            pass
    if not vals:
        return None
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


# --------------------------------------------------------------------------
# Diagnosis + advice
# --------------------------------------------------------------------------
def diagnose(task, model_key, train_score, cv_mean, cv_std, test_score, baseline):
    """Return dict(status, severity, messages). All thresholds are explicit."""
    msgs = []
    gap = train_score - cv_mean
    usable = cv_mean if task == "regression" else (cv_mean - baseline) / max(1e-9, 1 - baseline)
    status, severity = "good_fit", "ok"

    if usable < 0.10:
        status, severity = "no_signal", "bad"
        msgs.append(f"CV score {cv_mean:.3f} is barely above the dummy baseline ({baseline:.3f}): "
                    "the model finds almost no usable signal.")
    overfit = gap > 0.10
    if overfit:
        if status != "no_signal":
            status = "overfitting"
        severity = "bad" if (gap > 0.20 or status == "no_signal") else "warn"
        msgs.append(f"Train score {train_score:.3f} vs cross-validated {cv_mean:.3f} "
                    f"(gap {gap:.3f}): the model memorises training rows.")
    elif usable < 0.35 and status != "no_signal":
        status, severity = "underfitting", "warn"
        msgs.append(f"Train {train_score:.3f} and CV {cv_mean:.3f} are both low with a small gap "
                    f"({gap:.3f}): high bias / underfitting, or the features carry little signal.")
    if status == "good_fit":
        msgs.append(f"Train {train_score:.3f} vs CV {cv_mean:.3f} (gap {gap:.3f}): healthy generalisation.")
    if cv_std > 0.10 or (abs(cv_mean) > 1e-9 and cv_std > 0.5 * abs(cv_mean)):
        msgs.append(f"CV folds vary a lot (std {cv_std:.3f}): estimate is unstable "
                    "(small data or high-variance model).")
        if severity == "ok":
            severity = "warn"
    if test_score is not None and abs(test_score - cv_mean) > 2 * cv_std + 0.05:
        msgs.append(f"Test score {test_score:.3f} differs from CV {cv_mean:.3f} by more than expected "
                    "noise: the hold-out set may be small or unrepresentative; trust CV more.")
    if cv_mean >= 0.99:
        msgs.append("Near-perfect score: check for target leakage (a feature derived from the target).")
        severity = "warn" if severity == "ok" else severity
    return {"status": status, "severity": severity, "gap": float(gap), "overfit": bool(overfit),
            "messages": msgs}


def suggestions_for(task, model_key, diag, n_rows, n_features, metrics_ctx=None):
    s = []
    st = diag["status"]
    tree = model_key in ("random_forest_regressor", "random_forest_classifier",
                         "gradient_boosting_regressor", "gradient_boosting_classifier",
                         "adaboost_regressor", "adaboost_classifier")
    if diag.get("overfit"):
        if tree:
            s += ["Limit depth (max_depth 3-8) and raise min_samples_leaf / min_samples_split.",
                  "Boosting: lower learning_rate and use subsample < 1; use fewer estimators or early stopping."
                  if "gradient" in model_key or "adaboost" in model_key else
                  "Random forest: reduce max_features and raise min_samples_leaf."]
        elif model_key in ("ridge", "lasso", "logistic_regression"):
            s += ["Increase regularisation (larger alpha, or smaller C for logistic regression)."]
        elif model_key in ("svr", "svm"):
            s += ["Lower C and/or gamma to smooth the decision surface."]
        elif model_key.startswith("knn"):
            s += ["Increase n_neighbors; use weights='uniform'."]
        else:
            s += ["Use a regularised model (Ridge/Lasso) or fewer features."]
        s += ["Collect more training data, or reduce the number of features.",
              "Use the Auto tuning mode: the search maximises cross-validated (not train) score."]
    if st in ("underfitting", "no_signal"):
        if model_key in ("linear_regression", "ridge", "lasso", "logistic_regression"):
            s += ["Linear models may be too simple: try Random Forest / Gradient Boosting to capture non-linearity.",
                  "Add interaction / polynomial features."]
        elif tree:
            s += ["Increase model capacity: more estimators, larger max_depth, lower min_samples_leaf."]
        elif model_key in ("svr", "svm"):
            s += ["Raise C and try gamma='scale' with the RBF kernel."]
        elif model_key.startswith("knn"):
            s += ["Reduce n_neighbors."]
        s += ["Engineer informative features (ratios, aggregates, domain features).",
              "If every model scores near the baseline, the available features probably do not "
              "explain the target - more or better data is the real fix."]
    if not diag.get("overfit") and st == "good_fit":
        s += ["Fit is healthy. Gains now come from better features, more data, or an ensemble."]
    if n_rows < 500:
        s.append(f"Only {n_rows} training rows: scores are noisy; prefer simpler models and treat differences "
                 "below one CV standard deviation as ties.")
    if diag.get("unstable"):
        s.append("Repeat the experiment with a different seed or more data to confirm stability.")
    return s


# --------------------------------------------------------------------------
# Main entry point
# --------------------------------------------------------------------------
def _cv_for(task, y_train):
    if task == "classification":
        k = int(min(5, y_train.value_counts().min()))
        if k >= 2:
            return StratifiedKFold(k, shuffle=True, random_state=SEED)
    return KFold(5 if len(y_train) >= 25 else 3, shuffle=True, random_state=SEED)


def _sample(X, y, cap, task):
    if len(X) <= cap:
        return X, y, False
    strat = y if task == "classification" and y.value_counts().min() >= 2 else None
    Xs, _, ys, _ = train_test_split(X, y, train_size=cap, random_state=SEED, stratify=strat)
    return Xs, ys, True


def _clean(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v


def run_experiment(X, y, task, model_keys, mode, tuning, manual_params=None,
                   progress=None, should_cancel=None, split=None):
    """
    mode   : 'auto' (try every model) | 'manual' (selected models)
    tuning : 'auto' (randomised CV search) | 'manual' (user parameters, no search)
    Returns (results dict, {model_key: fitted_pipeline}, split tuple)
    """
    manual_params = manual_params or {}
    progress = progress or (lambda *a, **k: None)
    should_cancel = should_cancel or (lambda: False)
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    if len(X) < 20:
        raise ValueError(f"Only {len(X)} rows - need at least 20 to train and evaluate reliably.")

    tr, te, stratified = split if split else make_split(X, y, task)
    X_tr, X_te, y_tr, y_te = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
    pm_name, pm_scoring = primary_metric(task, y_tr)
    cv = _cv_for(task, y_tr)

    # --- baseline -----------------------------------------------------------
    dummy = DummyRegressor() if task == "regression" else DummyClassifier(strategy="most_frequent")
    dummy.fit(X_tr, y_tr)
    baseline = metric_value(pm_name, y_te, dummy.predict(X_te))
    cv_base = cross_validate(dummy, X_tr, y_tr, cv=cv, scoring=pm_scoring)["test_score"].mean()

    # --- leakage / data-quality hints ----------------------------------------
    warnings_out = []
    dup_rows = int(X.duplicated().sum())
    if dup_rows:
        te_set = set(map(tuple, X_te.astype(str).values))
        overlap = sum(1 for r in map(tuple, X_tr.astype(str).values) if r in te_set)
        if overlap:
            warnings_out.append(f"{overlap} training rows have an identical feature row in the test set "
                                "(duplicates inflate scores).")
    num_cols, _ = column_types(X_tr)
    for c in num_cols:
        try:
            yy = y_tr if task == "regression" else pd.factorize(y_tr)[0]
            r = abs(np.corrcoef(X_tr[c].fillna(X_tr[c].median()), yy)[0, 1])
            if r > 0.98:
                warnings_out.append(f"Feature '{c}' has |correlation| {r:.3f} with the target - "
                                    "likely target leakage.")
        except Exception:
            pass
    if task == "classification":
        vc = y_tr.value_counts(normalize=True)
        if vc.iloc[0] > 0.7:
            warnings_out.append(f"Imbalanced classes (majority {vc.iloc[0]:.0%}): "
                                f"selecting by {pm_name} instead of plain accuracy.")
        if not stratified:
            warnings_out.append("Some class has <2 samples: split is not stratified.")
    if len(X_tr) < 200:
        warnings_out.append(f"Small training set ({len(X_tr)} rows): expect noisy estimates.")

    results = {
        "task": task, "mode": mode, "tuning": tuning,
        "primary_metric": pm_name,
        "split": {"n_train": int(len(tr)), "n_test": int(len(te)), "test_size": TEST_SIZE,
                  "seed": SEED, "stratified": stratified, "cv_folds": cv.get_n_splits()},
        "n_features": int(X.shape[1]), "features": list(X.columns),
        "baseline": {"test": baseline, "cv": float(cv_base)},
        "warnings": warnings_out, "models": [], "best_key": None,
    }
    fitted = {}
    total = len(model_keys)
    t_all = time.time()

    for i, key in enumerate(model_keys):
        if should_cancel():
            raise Cancelled()
        label = registry_entry(task, key)["label"]

        def emit(msg, frac=0.0, **upd):
            """frac = progress inside this model (0..1); overall reserves the last 8% for diagnostics."""
            progress(key, i, total, msg, overall=min(0.92, 0.92 * (i + frac) / total), upd=upd)

        emit(f"{label}: starting", 0.0, state="running", stage="Starting")
        rec = {"key": key, "label": label, "status": "ok", "error": None}
        t0 = time.time()
        try:
            tuned = tuning == "auto"
            if tuned:
                base_pipe = build_pipeline(task, key, X_tr)
                space = search_space(key)
                Xs, ys, sampled = _sample(X_tr, y_tr, SEARCH_ROW_CAP.get(key, DEFAULT_SEARCH_ROWS), task)
                rec["search_rows"] = int(len(Xs))
                cvs = _cv_for(task, ys)
                if space:
                    # random search: scikit-learn defaults first, then sampled candidates (same CV for all)
                    cands = [{}] + list(ParameterSampler(space, n_iter=n_search_iter(key, len(Xs)),
                                                         random_state=SEED))
                    best = None
                    for ci, cand in enumerate(cands, 1):
                        if should_cancel():
                            raise Cancelled()
                        emit(f"{label}: tuning, candidate {ci}/{len(cands)}"
                             + (f" (best CV so far {best['mean']:.3f})" if best else ""),
                             0.05 + 0.75 * (ci - 1) / len(cands), state="running",
                             stage="Tuning", detail=f"candidate {ci}/{len(cands)}",
                             cv=best["mean"] if best else None)
                        res = cross_validate(clone(base_pipe).set_params(**cand), Xs, ys, cv=cvs,
                                             scoring=pm_scoring, return_train_score=True,
                                             n_jobs=_jobs(), error_score="raise")
                        mean = float(res["test_score"].mean())
                        if best is None or mean > best["mean"]:
                            best = {"mean": mean, "std": float(res["test_score"].std()),
                                    "train": float(res["train_score"].mean()),
                                    "folds": [float(v) for v in res["test_score"]], "params": cand}
                    best_params = {k.replace("model__", ""): _clean(v) for k, v in best["params"].items()}
                    cv_mean, cv_std, cv_train, fold_scores = best["mean"], best["std"], best["train"], best["folds"]
                    rec["n_candidates"] = len(cands)
                else:
                    best_params = {}
                    emit(f"{label}: cross-validating", 0.4, state="running", stage="Cross-validating")
                    res = cross_validate(base_pipe, Xs, ys, cv=cvs, scoring=pm_scoring,
                                         return_train_score=True, n_jobs=_jobs(), error_score="raise")
                    cv_mean, cv_std = float(res["test_score"].mean()), float(res["test_score"].std())
                    cv_train = float(res["train_score"].mean())
                    fold_scores = [float(v) for v in res["test_score"]]
                rec["params"] = best_params
                rec["params_source"] = "auto-tuned (random search incl. defaults, CV on train rows only)"
                rec["cv_note"] = ("CV score of the best candidate; slightly optimistic because it was "
                                  "selected from several candidates. Test score is the unbiased figure.")
                fit_pipe = build_pipeline(task, key, X_tr, best_params)
            else:
                params = parse_manual_params(task, key, manual_params.get(key, {}))
                fit_pipe = build_pipeline(task, key, X_tr, params)
                emit(f"{label}: cross-validating ({cv.get_n_splits()} folds)", 0.15,
                     state="running", stage="Cross-validating")
                res = cross_validate(clone(fit_pipe), X_tr, y_tr, cv=cv, scoring=pm_scoring,
                                     return_train_score=True, n_jobs=_jobs(), error_score="raise")
                cv_mean, cv_std = float(res["test_score"].mean()), float(res["test_score"].std())
                cv_train = float(res["train_score"].mean())
                fold_scores = [float(v) for v in res["test_score"]]
                rec["params"] = params
                rec["params_source"] = "your manual parameters (defaults for anything not set)"
                rec["search_rows"] = int(len(X_tr))

            if should_cancel():
                raise Cancelled()
            # final fit on (capped for quadratic models) full training rows
            emit(f"{label}: fitting final model (CV {cv_mean:.3f})", 0.85, state="running",
                 stage="Final fit", cv=cv_mean)
            fit_X, fit_y = X_tr, y_tr
            if key in QUADRATIC and len(X_tr) > QUADRATIC_CAP:
                fit_X, fit_y, _ = _sample(X_tr, y_tr, QUADRATIC_CAP, task)
                rec["fit_rows_capped"] = int(len(fit_X))
                results["warnings"].append(
                    f"{label}: fitted on a {len(fit_X):,}-row sample of {len(X_tr):,} training rows "
                    "(kernel methods are quadratic in rows).")
            fit_pipe.fit(fit_X, fit_y)

            emit(f"{label}: scoring on train and test sets", 0.95, state="running", stage="Scoring")
            train_m = full_metrics(task, fit_pipe, X_tr, y_tr)
            test_m = full_metrics(task, fit_pipe, X_te, y_te)
            test_pred = fit_pipe.predict(X_te)
            rec.update({
                "cv_mean": cv_mean, "cv_std": cv_std, "cv_train_mean": cv_train,
                "cv_folds": fold_scores,
                "train_metrics": train_m, "test_metrics": test_m,
                "train_score": train_m[pm_name], "test_score": test_m[pm_name],
                "test_ci": bootstrap_ci(pm_name, y_te, test_pred),
                "fit_time": round(time.time() - t0, 2),
            })
            diag = diagnose(task, key, rec["train_score"], cv_mean, cv_std, rec["test_score"],
                            float(cv_base))
            diag["unstable"] = cv_std > 0.10
            rec["diagnosis"] = diag
            rec["suggestions"] = suggestions_for(task, key, diag, len(X_tr), X.shape[1])
            fitted[key] = fit_pipe
            emit(f"Finished {label}: CV {cv_mean:.3f} | test {rec['test_score']:.3f} ({diag['status'].replace('_', ' ')})",
                 1.0, state="done", stage="Done", cv=cv_mean, train=rec["train_score"],
                 test=rec["test_score"], fit=diag["status"], seconds=rec["fit_time"], detail="")
        except Cancelled:
            raise
        except Exception as e:
            rec.update({"status": "failed", "error": f"{type(e).__name__}: {e}"[:400],
                        "fit_time": round(time.time() - t0, 2)})
            emit(f"{label} failed: {rec['error']}", 1.0, state="failed", stage="Failed",
                 error=rec["error"], seconds=rec["fit_time"])
        results["models"].append(rec)

    ok = [m for m in results["models"] if m["status"] == "ok"]
    if not ok:
        errs = "; ".join(f"{m['label']}: {m['error']}" for m in results["models"])
        raise ValueError(f"Every selected model failed. {errs}")

    # rank by cross-validated score (never by the test set)
    ok.sort(key=lambda m: m["cv_mean"], reverse=True)
    best = ok[0]
    results["best_key"] = best["key"]
    for rank, m in enumerate(ok, 1):
        m["rank"] = rank
        m["tied_with_best"] = (best["cv_mean"] - m["cv_mean"]) <= max(best["cv_std"], 1e-9)
    results["selection_rule"] = (f"Best model chosen by mean {pm_name} in {cv.get_n_splits()}-fold "
                                 "cross-validation on the training rows. The test set was not used to choose.")

    # --- deep diagnostics for the best model ----------------------------------
    progress(best["key"], total, total, "Computing diagnostics for best model (importance, learning curve)",
             overall=0.93, upd={})
    bp = fitted[best["key"]]
    try:
        pred = bp.predict(X_te)
        if task == "regression":
            n = min(400, len(pred))
            idx = np.random.default_rng(SEED).choice(len(pred), n, replace=False)
            resid = (y_te.values - pred)
            results["residuals"] = {
                "actual": [float(v) for v in y_te.values[idx]],
                "predicted": [float(v) for v in pred[idx]],
                "residual_mean": float(resid.mean()), "residual_std": float(resid.std()),
            }
        else:
            labels = sorted(y.unique().tolist(), key=str)
            cm = confusion_matrix(y_te, pred, labels=labels)
            results["confusion"] = {"labels": [str(l) for l in labels], "matrix": cm.tolist()}
    except Exception as e:
        results["warnings"].append(f"Could not compute prediction diagnostics: {e}")

    progress(best["key"], total, total, "Computing feature importance", overall=0.95, upd={})
    try:
        Xi, yi = (X_te, y_te) if len(X_te) <= 3000 else _sample(X_te, y_te, 3000, task)[:2]
        pi = permutation_importance(bp, Xi, yi, n_repeats=5, random_state=SEED, scoring=pm_scoring, n_jobs=1)
        order = np.argsort(pi.importances_mean)[::-1][:15]
        results["feature_importance"] = [
            {"feature": X.columns[j], "importance": float(pi.importances_mean[j]),
             "std": float(pi.importances_std[j])} for j in order]
        results["importance_note"] = ("Permutation importance on the test set: drop in "
                                      f"{pm_name} when a column is shuffled (works for every model).")
    except Exception as e:
        results["warnings"].append(f"Feature importance unavailable: {e}")

    progress(best["key"], total, total, "Computing learning curve", overall=0.97, upd={})
    try:
        Xl, yl, _ = _sample(X_tr, y_tr, 8000, task)
        sizes, trs, vas = learning_curve(
            clone(bp), Xl, yl, train_sizes=np.linspace(0.2, 1.0, 5), cv=_cv_for(task, yl),
            scoring=pm_scoring, n_jobs=_jobs(), random_state=SEED, shuffle=True)
        lc = {"sizes": [int(s) for s in sizes], "train": trs.mean(1).tolist(), "val": vas.mean(1).tolist(),
              "val_std": vas.std(1).tolist()}
        slope = lc["val"][-1] - lc["val"][-2]
        gap = lc["train"][-1] - lc["val"][-1]
        if slope > 0.01 and gap > 0.05:
            lc["advice"] = "Validation score is still rising with more data: collecting more rows should help."
        elif gap > 0.10:
            lc["advice"] = "Large persistent train/validation gap: regularise or simplify the model."
        elif lc["val"][-1] < 0.5 and task == "regression" or (gap < 0.05 and lc["val"][-1] - cv_base < 0.1):
            lc["advice"] = ("Both curves have plateaued low: more data won't help; "
                            "improve features or use a more flexible model.")
        else:
            lc["advice"] = "Curves have converged with a small gap: the model is well-fitted for this data."
        results["learning_curve"] = lc
    except Exception as e:
        results["warnings"].append(f"Learning curve unavailable: {e}")

    # overall recommendations
    rec_all = []
    n_over = sum(m["diagnosis"]["overfit"] for m in ok)
    n_under = sum(m["diagnosis"]["status"] in ("underfitting", "no_signal") for m in ok)
    if n_under == len(ok):
        rec_all.append("Every model underfits or finds no signal: the features (not the algorithm) are the "
                       "limit. Add informative features or data before tuning further.")
    if n_over >= max(1, len(ok) // 2):
        rec_all.append("Most models overfit: get more data, drop noisy features, or increase regularisation.")
    tied = [m["label"] for m in ok if m["tied_with_best"]]
    if len(tied) > 1:
        rec_all.append("Statistically tied with the best (within 1 CV std): " + ", ".join(tied) +
                       ". Prefer the simplest / fastest of these.")
    if len(ok) >= 2 and best["test_score"] < baseline + 0.02:
        rec_all.append("Best model barely beats the dummy baseline on the test set - treat predictions with caution.")
    results["recommendations"] = rec_all
    results["total_time"] = round(time.time() - t_all, 1)
    return results, fitted, (tr, te, stratified)


def default_models(task):
    return list(MODEL_REGISTRY[task].keys())


def score_features(X, y, task, train_idx):
    """Relevance of each raw column, computed on TRAIN rows only (mutual information)."""
    from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
    Xt = X.iloc[train_idx].copy()
    yt = y.iloc[train_idx]
    discrete = []
    for c in Xt.columns:
        if is_numeric_dtype(Xt[c]):
            Xt[c] = Xt[c].fillna(Xt[c].median())
            discrete.append(False)
        else:
            Xt[c] = pd.factorize(Xt[c].fillna("missing"))[0]
            discrete.append(True)
    fn = mutual_info_classif if task == "classification" else mutual_info_regression
    mi = fn(Xt.values, yt.values if task == "regression" else pd.factorize(yt)[0],
            discrete_features=np.array(discrete), random_state=SEED)
    return dict(zip(Xt.columns, [float(v) for v in mi]))


def reproduce_script(task, key, params, features, target, split_info, dropped, results, best_test=None):
    """Standalone script that reproduces the reported numbers with plain scikit-learn."""
    cls = registry_entry(task, key)["model"]
    scale = key in SCALE_SENSITIVE
    pm = results["primary_metric"]
    p = dict(params)
    p.setdefault("random_state", SEED) if "random_state" in cls().get_params() else None
    pstr = ", ".join(f"{k}={v!r}" for k, v in p.items())
    strat = "y" if split_info.get("stratified") else "None"
    return f'''# Reproduces the AutoML platform result with plain scikit-learn.
# Run:  python reproduce.py your_data.csv
import sys, numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from {cls.__module__} import {cls.__name__}
from sklearn.metrics import {"r2_score" if task == "regression" else "accuracy_score, balanced_accuracy_score"}

TARGET = {target!r}
FEATURES = {list(features)!r}

df = pd.read_csv(sys.argv[1])
# same light cleaning the platform applies on upload
df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
df = df.replace(["", " ", "NA", "N/A", "null", "None", "?", "nan"], np.nan)
df = df[df[TARGET].notna()].reset_index(drop=True)
X, y = df[FEATURES].copy(), df[TARGET]
{"y = pd.to_numeric(y)" if task == "regression" else "y = y.astype(int) if pd.api.types.is_numeric_dtype(y) else y.astype(str)"}
for c in X.columns:                      # numeric-looking text -> numbers
    if not pd.api.types.is_numeric_dtype(X[c]):
        conv = pd.to_numeric(X[c], errors="coerce")
        if conv.notna().sum() / max(1, X[c].notna().sum()) >= 0.95:
            X[c] = conv

X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size={TEST_SIZE}, random_state={SEED}, stratify={strat})

num = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
cat = [c for c in X.columns if c not in num]
parts = []
if num:
    parts.append(("num", Pipeline([("impute", SimpleImputer(strategy="median"){', ("scale", StandardScaler())' if scale else ''})]), num))
if cat:
    parts.append(("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                   ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01, sparse_output=False))]), cat))
pipe = Pipeline([("prep", ColumnTransformer(parts)), ("model", {cls.__name__}({pstr}))])

pipe.fit(X_tr, y_tr)
pred = pipe.predict(X_te)
{"print('Test R2 :', r2_score(y_te, pred))" if task == "regression" else "print('Test accuracy         :', accuracy_score(y_te, pred)); print('Test balanced accuracy:', balanced_accuracy_score(y_te, pred))"}
print('Train score        :', pipe.score(X_tr, y_tr))
print('CV score (train)   :', cross_val_score(pipe, X_tr, y_tr, cv=5).mean())
# Platform reported primary metric ({pm}) on test: {best_test}
'''
