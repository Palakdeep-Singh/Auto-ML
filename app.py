import os
import math
import io
import json
import time
import logging
import threading
import warnings

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import joblib

from datetime import datetime
from flask import Flask, render_template, request, redirect, send_file, url_for, jsonify, flash, Response
from pandas.api.types import is_numeric_dtype
from sklearn.exceptions import ConvergenceWarning

from automl.models_registry import MODEL_REGISTRY
from automl import ai as AI
from automl.state import DATASTORE, TRAINING_STATUS, PROCESS_STATUS
from automl.utils import (generate_eda_report, create_visualizations, get_column_analysis,
                          detect_column_type, safe_numeric_conversion)

# ---------------------------------------------------------------------------
# Warnings suppression
# ---------------------------------------------------------------------------
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=ConvergenceWarning)
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=RuntimeWarning)
warnings.filterwarnings('ignore', message='Objective did not converge')
warnings.filterwarnings('ignore', message='Duality gap')
warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# Logging (replaces all print statements)
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)
AI.load_env(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = Flask(__name__)
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "25"))
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
MAX_ROWS = int(os.environ.get("MAX_ROWS", "50000" if os.environ.get("RENDER") else "500000"))
app.secret_key = os.environ.get('SECRET_KEY', 'dev-fallback-key-change-in-production')

# ---------------------------------------------------------------------------
# Jinja2 filters  (defined once, registered once)
# ---------------------------------------------------------------------------
def format_number_filter(value):
    """Jinja2 filter: format numbers with commas and smart decimal places."""
    try:
        if value is None:
            return "N/A"
        if isinstance(value, float):
            if math.isnan(value) or math.isinf(value):
                return "N/A"
            if value == int(value):
                return f"{int(value):,}"
            if abs(value) >= 1:
                return f"{value:,.4f}"
            return f"{value:.6f}"
        if isinstance(value, int):
            return f"{value:,}"
        return str(value)
    except Exception:
        return str(value)

def float_filter(value):
    """Convert to float safely."""
    try:
        return float(value)
    except Exception:
        return 0.0

def replace_filter(s, old, new):
    """Jinja2 replace filter."""
    return s.replace(old, new)

def title_filter(s):
    """Jinja2 title filter."""
    return s.title()

app.jinja_env.filters['format_number']        = format_number_filter
app.jinja_env.filters['format_number_filter'] = format_number_filter
app.jinja_env.filters['float']                = float_filter
app.jinja_env.filters['replace_str']          = replace_filter
app.jinja_env.filters['title_str']            = title_filter

# ---------------------------------------------------------------------------
# Context processors  (single consolidated processor)
# ---------------------------------------------------------------------------
@app.context_processor
def inject_template_context():
    """Expose all necessary variables and helpers to every template."""
    return {
        "DATASTORE":            DATASTORE,
        "TRAINING_STATUS":      TRAINING_STATUS,
        "datetime":             datetime,
        "now":                  datetime.now,
        "format_number_filter": format_number_filter,
    }

# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Upload: parse -> clean -> profile -> charts, with real progress
# ---------------------------------------------------------------------------
NA_TOKENS = ["", " ", "NA", "N/A", "null", "None", "?", "nan"]
UPLOAD_STATUS = {"id": 0, "stage": -1, "progress": 0, "message": "Idle", "done": False, "error": None}
UPLOAD_STAGES = ["Parsing rows", "Cleaning columns", "Profiling data", "Building charts"]


def _detect_sep(head: str) -> str:
    lines = [l for l in head.splitlines() if l.strip()][:20]
    best, best_score = ",", -1
    for sep in [",", ";", "\t", "|"]:
        counts = [l.count(sep) for l in lines]
        if not counts or counts[0] == 0:
            continue
        consistent = sum(1 for c in counts if c == counts[0])
        score = consistent * 1000 + counts[0]
        if score > best_score:
            best, best_score = sep, score
    return best


def _ingest(raw: bytes, filename: str, progress=lambda *a: None):
    """Parse + clean + profile an uploaded CSV into DATASTORE. Raises ValueError with a user-facing message."""
    if not filename.lower().endswith(".csv"):
        raise ValueError("Only CSV files allowed")
    if not raw.strip():
        raise ValueError("Empty dataset")
    DATASTORE.clear()
    DATASTORE["processing_complete"] = False

    progress(0, 5, "Detecting separator and parsing rows")
    head = raw[:20000].decode("utf-8", errors="ignore")
    sep = _detect_sep(head)
    try:
        df = pd.read_csv(io.BytesIO(raw), sep=sep, na_values=NA_TOKENS, encoding_errors="replace",
                         low_memory=False)
    except Exception as e:
        raise ValueError(f"Could not parse this file as CSV: {str(e)[:150]}")
    if len(df.columns) == 0 or len(df) == 0:
        raise ValueError("Empty dataset")
    if len(df) > MAX_ROWS:
        raise ValueError(f"This file has {len(df):,} rows; this server is limited to {MAX_ROWS:,} rows "
                         "(memory). Please upload a random sample of your data.")
    DATASTORE["original_df"] = df
    DATASTORE["original_missing"] = {
        "numeric": int(df.select_dtypes(include="number").isna().sum().sum()),
        "categorical": int(df.select_dtypes(exclude="number").isna().sum().sum())}

    progress(1, 30, f"Cleaning column names ({len(df):,} rows x {len(df.columns)} columns)")
    df_clean = df.copy()
    df_clean.columns = [str(c).strip().lower().replace(" ", "_") for c in df_clean.columns]
    drop = [c for c in df_clean.columns
            if c.startswith("unnamed") or c in ("index", "id", "row")]
    if drop:
        df_clean = df_clean.drop(columns=drop)
        logger.info("Removed index columns during upload: %s", drop)
    empty = df_clean.columns[df_clean.isna().all()].tolist()
    if empty:
        df_clean = df_clean.drop(columns=empty)
    DATASTORE["cleaned_df"] = df_clean
    DATASTORE["current_df"] = df_clean.copy()

    progress(2, 55, "Profiling types, missing values and statistics")
    DATASTORE["eda_report"] = generate_eda_report(df_clean)

    progress(3, 75, "Building charts")
    try:
        DATASTORE["viz_data"] = create_visualizations(
            df_clean.sample(2000, random_state=42) if len(df_clean) > 2000 else df_clean)
    except Exception as e:
        logger.warning("Visualization error: %s", e)
        DATASTORE["viz_data"] = {}
    DATASTORE["processing_complete"] = True
    progress(4, 100, "Done")


def _upload_worker(job, raw, filename):
    def prog(stage, pct, msg):
        if UPLOAD_STATUS["id"] == job:
            UPLOAD_STATUS.update({"stage": stage, "progress": pct, "message": msg})
    try:
        _ingest(raw, filename, prog)
        if UPLOAD_STATUS["id"] == job:
            UPLOAD_STATUS.update({"done": True, "error": None, "progress": 100, "message": "Done"})
    except ValueError as e:
        if UPLOAD_STATUS["id"] == job:
            UPLOAD_STATUS.update({"done": True, "error": str(e), "message": str(e)})
    except Exception as e:
        logger.error("Upload failed: %s", e, exc_info=True)
        if UPLOAD_STATUS["id"] == job:
            UPLOAD_STATUS.update({"done": True, "error": "Could not process this file: " + str(e)[:150]})


@app.route("/api/upload", methods=["POST"])
def api_upload():
    """Raw body upload (optionally gzip-compressed by the browser). Returns at once; poll /api/upload_status."""
    import zlib
    raw = request.get_data(cache=False)
    name = request.headers.get("X-Filename", "upload.csv")
    if request.headers.get("X-Encoding") == "gzip":
        try:
            d = zlib.decompressobj(16 + zlib.MAX_WBITS)
            raw = d.decompress(raw, MAX_UPLOAD_MB * 1024 * 1024 + 1)
            if d.unconsumed_tail:
                return jsonify({"error": f"File too large (limit {MAX_UPLOAD_MB} MB uncompressed)."}), 413
        except zlib.error:
            return jsonify({"error": "The compressed upload was corrupted. Please try again."}), 400
    if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
        return jsonify({"error": f"File too large (limit {MAX_UPLOAD_MB} MB)."}), 413
    job = UPLOAD_STATUS["id"] + 1
    UPLOAD_STATUS.update({"id": job, "stage": -1, "progress": 2, "message": "Received - starting",
                          "done": False, "error": None})
    threading.Thread(target=_upload_worker, args=(job, raw, name), daemon=True).start()
    return jsonify({"started": True, "job": job}), 202


@app.route("/api/upload_status")
def api_upload_status():
    return jsonify({**UPLOAD_STATUS, "stages": UPLOAD_STAGES})


@app.route("/", methods=["GET", "POST"])
def index():
    """Home page. POST is the no-JavaScript fallback for uploads."""
    if request.method == "POST":
        file = request.files.get("file")
        if not file:
            return render_template("upload.html", error="No file selected")
        try:
            _ingest(file.read(), file.filename or "", lambda *a: None)
            return redirect(url_for("dataset_overview"))
        except ValueError as e:
            return render_template("upload.html", error=str(e))
        except Exception as e:
            logger.error("Upload failed: %s", e, exc_info=True)
            return render_template("upload.html", error=f"Error processing file: {str(e)[:150]}")
    return render_template("index.html")


@app.route("/overview")
def dataset_overview():
    df = DATASTORE.get("cleaned_df")
    if df is None:
        return redirect(url_for("index"))
    eda_report = DATASTORE.get("eda_report") or generate_eda_report(df)
    viz_data = DATASTORE.get("viz_data")
    if viz_data is None:
        try:
            viz_data = create_visualizations(df.sample(2000, random_state=42) if len(df) > 2000 else df)
        except Exception as e:
            logger.warning("Visualization error: %s", e)
            viz_data = {}
        DATASTORE["viz_data"] = viz_data
    sample_data = df.head(10).to_html(classes="table table-striped table-bordered", index=False, na_rep="N/A")
    return render_template("dataset_overview.html", overview=eda_report["overview"],
                           columns=eda_report["columns"], sample_data=sample_data, viz_data=viz_data,
                           column_count=len(df.columns), row_count=len(df))


# ===========================================================================
# PIPELINE ROUTES (rewritten around automl.engine -- leak-free training)
# ===========================================================================
from automl import engine as E


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        v = float(o)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(o, float):
        return None if (math.isnan(o) or math.isinf(o)) else o
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    return o


@app.route("/target", methods=["GET", "POST"])
def select_target():
    df = DATASTORE.get("cleaned_df")
    if df is None:
        return redirect(url_for("index"))

    dataset_size = len(df)
    is_large_dataset = dataset_size > 10000
    if "column_analysis" not in DATASTORE:
        DATASTORE["column_analysis"] = get_column_analysis(df)
    column_analysis = DATASTORE["column_analysis"]

    def render_err(msg):
        return render_template("target.html", columns=df.columns.tolist(),
                               column_analysis=column_analysis, dataset_size=dataset_size,
                               is_large_dataset=is_large_dataset, error=msg)

    if request.method == "POST":
        target_col = request.form.get("target")
        task_override = request.form.get("task_override", "auto")
        if not target_col or target_col not in df.columns:
            return render_err("Please select a target column")
        try:
            X, y, task, notes, dropped = E.prepare_features(
                df, target_col, None if task_override == "auto" else task_override)
        except Exception as e:
            logger.error("Target preparation failed: %s", e, exc_info=True)
            return render_err(f"Could not prepare target '{target_col}': {e}")

        if len(y) < 20:
            return render_err(f"Only {len(y)} usable rows - need at least 20.")
        if task == "classification" and y.nunique() < 2:
            return render_err("The target has only one class - nothing to learn.")
        if task == "classification" and y.nunique() > 50:
            return render_err(f"The target has {y.nunique()} distinct classes. "
                              "Choose 'Regression' under Problem Type or a different column.")

        # reset everything downstream of the target
        for k in ("X_processed", "selected_features", "feature_scores", "training_results",
                  "best_model", "fitted_models", "fe_summary", "feature_engineering_summary",
                  "split_info"):
            DATASTORE.pop(k, None)
        TRAINING_STATUS.update({"running": False, "done": False, "error": None, "message": "Idle",
                                "progress": 0, "current_model": None})
        PROCESS_STATUS.update({"progress": 0, "stage": "idle", "operation": "", "message": "",
                               "done": False, "error": None})

        series = df[target_col]
        DATASTORE.update({
            "target_column": target_col, "task_type": task, "task_override": task_override,
            "X_original": X, "y_aligned": y, "y": y,
            "target_stats": {"total_rows": len(series), "missing_count": int(series.isna().sum()),
                             "unique_values": int(series.nunique()), "dtype": str(series.dtype)},
            "target_info": {"type": task},
            "prep_notes": notes, "dropped_columns": dropped,
        })
        msgs = list(notes)
        if task == "classification":
            share = y.value_counts(normalize=True).iloc[0]
            if share > 0.7:
                msgs.append(f"Class imbalance: majority class is {share:.0%}. Models are ranked by "
                            "balanced accuracy instead of accuracy.")
        if len(y) < 200:
            msgs.append(f"Small dataset ({len(y)} rows): results will be noisy.")
        DATASTORE["target_summary"] = {
            "column": target_col, "task_type": task, "original_rows": len(series),
            "final_rows": len(y), "dropped_rows": len(series) - len(y),
            "unique_values": int(series.nunique()), "dtype": str(series.dtype)}
        for m in msgs:
            flash(m, "info")
        return redirect(url_for("fe_auto"))

    previous_target = DATASTORE.get("target_column", "")
    return render_template("target.html", columns=df.columns.tolist(), column_analysis=column_analysis,
                           dataset_size=dataset_size, is_large_dataset=is_large_dataset,
                           previous_target=previous_target,
                           previous_override=DATASTORE.get("task_override", "auto"))


# ---------------------------------------------------------------------------
# Preprocessing (analysis only: every fitted step lives inside the model
# pipeline and is fit on training rows, so nothing here can leak)
# ---------------------------------------------------------------------------
@app.route("/fe_auto", methods=["GET"])
def fe_auto():
    X_original = DATASTORE.get("X_original")
    if X_original is None:
        flash("Missing feature data. Please select a target column first.", "error")
        return redirect(url_for("select_target"))
    PROCESS_STATUS.update({"progress": 0, "stage": "idle", "operation": "", "message": "",
                           "done": False, "error": None})
    return render_template("fe_auto.html", task_type=DATASTORE.get("task_type"),
                           target_column=DATASTORE.get("target_column"),
                           x_shape=X_original.shape, y_length=len(DATASTORE["y_aligned"]),
                           zero_inflated_info=None, display_message="", has_data=True)


def _run_preprocessing(X, y, task):
    try:
        import automl.state as state
        state.PROCESS_STATUS.update({"progress": 15, "stage": "running", "operation": "Profiling",
                                     "message": "Profiling columns", "done": False, "error": None})
        num, cat = E.column_types(X)
        n_missing = int(X.isna().sum().sum())
        state.PROCESS_STATUS.update({"progress": 55, "message": "Planning preprocessing"})
        tr, te, stratified = E.make_split(X, y, task)
        DATASTORE["split_info"] = (tr, te, stratified)
        dropped = DATASTORE.get("dropped_columns", {})
        original_cols = DATASTORE.get("cleaned_df").shape[1] - 1
        DATASTORE["X_processed"] = X
        DATASTORE["selected_features"] = list(X.columns)
        DATASTORE["fe_summary"] = {
            "features_before": original_cols, "features_after": X.shape[1],
            "rows_before": DATASTORE["target_stats"]["total_rows"],
            "rows_dropped": DATASTORE["target_stats"]["total_rows"] - len(X),
            "numeric_imputation": f"Median imputation on {len(num)} numeric column(s)",
            "categorical_imputation": f"Most-frequent imputation on {len(cat)} categorical column(s)",
            "one_hot_encoding": "One-hot encoding (rare categories <1% grouped)" if cat else "No categorical columns",
            "frequency_encoding": "Standard scaling for scale-sensitive models (linear, SVM, KNN)",
            "final_features_count": X.shape[1], "n_numeric": len(num), "n_categorical": len(cat),
            "n_missing_cells": n_missing, "dropped_columns": [{"column": c, "reason": r} for c, r in dropped.items()],
            "notes": DATASTORE.get("prep_notes", []),
            "split": {"train": len(tr), "test": len(te), "stratified": stratified},
        }
        DATASTORE["feature_engineering_summary"] = DATASTORE["fe_summary"]
        state.PROCESS_STATUS.update({"progress": 100, "stage": "complete", "operation": "Completed",
                                     "message": "Preprocessing plan ready", "done": True, "error": None})
    except Exception as e:
        logger.error("Preprocessing failed: %s", e, exc_info=True)
        import automl.state as state
        state.PROCESS_STATUS.update({"progress": 100, "stage": "error", "operation": "Failed",
                                     "message": str(e), "done": True, "error": str(e)})


@app.route("/fe_auto/start", methods=["POST"])
def fe_auto_start():
    import automl.state as state
    X, y = DATASTORE.get("X_original"), DATASTORE.get("y_aligned")
    if X is None or y is None:
        return jsonify({"status": "error", "message": "Select a target column first."}), 400
    state.PROCESS_STATUS.update({"progress": 0, "stage": "running", "operation": "Starting",
                                 "message": "Starting", "done": False, "error": None})
    threading.Thread(target=_run_preprocessing, args=(X, y, DATASTORE["task_type"]), daemon=True).start()
    return jsonify({"status": "started", "message": "Preprocessing started"})


@app.route("/api/fe_progress")
def api_fe_progress():
    return jsonify({"progress": 100 if DATASTORE.get("X_processed") is not None else 0,
                    "is_complete": DATASTORE.get("X_processed") is not None})


@app.route("/api/fe_summary")
def fe_summary():
    summary = DATASTORE.get("fe_summary")
    return jsonify({"ready": True, **_jsonable(summary)} if summary else {"ready": False})


@app.route("/api/processing_status")
def processing_status():
    import automl.state as state
    return jsonify(state.PROCESS_STATUS)


@app.route("/feature_selection", methods=["GET", "POST"])
def feature_selection():
    X, y = DATASTORE.get("X_processed"), DATASTORE.get("y_aligned")
    task = DATASTORE.get("task_type")
    if X is None or y is None:
        return redirect(url_for("fe_auto"))
    tr = DATASTORE["split_info"][0]
    Xr, yr = X.reset_index(drop=True), y.reset_index(drop=True)

    if "feature_scores" not in DATASTORE:
        try:
            DATASTORE["feature_scores"] = E.score_features(Xr, yr, task, tr)   # TRAIN rows only
        except Exception as e:
            logger.warning("Feature scoring failed: %s", e)
            DATASTORE["feature_scores"] = {c: 0.0 for c in X.columns}
    scores = DATASTORE["feature_scores"]

    if request.method == "POST":
        method = request.form.get("selection_method", "auto")
        total = X.shape[1]
        n = total
        if method == "manual":
            try:
                n = max(1, min(total, int(request.form.get("n_features", total))))
            except ValueError:
                n = total
        ranked = sorted(X.columns, key=lambda c: scores.get(c, 0), reverse=True)
        DATASTORE["selected_features"] = [c for c in X.columns if c in set(ranked[:n])]
        DATASTORE["selection_method"] = f"mutual information on training rows (top {n} of {total})" \
            if n < total else "all features kept (selection happens inside CV-safe pipelines)"
        return redirect(url_for("model_training_ui"))

    max_score = max(scores.values()) if scores else 1.0
    feature_stats = [{"name": c, "type": "numeric" if is_numeric_dtype(X[c]) else "categorical",
                      "relevance": scores.get(c, 0.0),
                      "relevance_pct": int(100 * scores.get(c, 0.0) / max_score) if max_score > 0 else 0}
                     for c in sorted(X.columns, key=lambda c: scores.get(c, 0), reverse=True)]
    total = X.shape[1]
    return render_template("feature_selection.html", total_features=total, default_n_features=total,
                           feature_stats=feature_stats[:30], task_type=task, has_data=True)


# ---------------------------------------------------------------------------
# Model training
# ---------------------------------------------------------------------------
@app.route("/model_training", methods=["GET"])
def model_training_ui():
    if DATASTORE.get("X_processed") is None:
        return redirect(url_for("feature_selection"))
    task = DATASTORE.get("task_type", "regression")
    feats = DATASTORE.get("selected_features") or list(DATASTORE["X_processed"].columns)
    split = DATASTORE.get("split_info")
    return render_template(
        "model_training.html", task_type=task, n_features=len(feats),
        n_train=len(split[0]) if split else 0, n_test=len(split[1]) if split else 0,
        models=[{"key": k, "label": v["label"]} for k, v in MODEL_REGISTRY[task].items()],
        target_column=DATASTORE.get("target_column"))


@app.route("/api/models/<task_group>")
def get_available_models(task_group):
    g = "classification" if "classification" in task_group.lower() else \
        "regression" if "regression" in task_group.lower() else None
    if g not in MODEL_REGISTRY:
        return jsonify(success=False, error=f"Invalid task group: {task_group}"), 400
    return jsonify(success=True, task_group=g, models=[
        {"key": k, "label": v["label"], "param_count": len(E.param_specs(g, k))}
        for k, v in MODEL_REGISTRY[g].items()])


@app.route("/api/model_params/<task_type>/<model_key>")
def api_model_parameters(task_type, model_key):
    g = "classification" if "classification" in task_type else "regression"
    if model_key not in MODEL_REGISTRY[g]:
        return jsonify(success=False, error=f"Model {model_key} not found"), 404
    return jsonify(success=True, model_key=model_key, model_label=MODEL_REGISTRY[g][model_key]["label"],
                   parameters=_jsonable(E.param_specs(g, model_key)))


def _train_worker(X, y, task, keys, mode, tuning, manual, split):
    try:
        def prog(key, i, total, msg, overall=None, upd=None):
            st = {"current_model": key, "model_index": min(i + 1, total), "completed_models": i,
                  "total_models": total, "message": msg, "stage": (upd or {}).get("stage") or msg,
                  "heartbeat": time.time()}
            if overall is not None:
                st["progress"] = overall
            TRAINING_STATUS.update(st)
            if upd:
                for m in TRAINING_STATUS.get("models", []):
                    if m["key"] == key:
                        m.update({k: v for k, v in upd.items() if v is not None or k == "detail"})
            log = TRAINING_STATUS.setdefault("log", [])
            if not log or log[-1]["msg"] != msg:
                log.append({"t": round(time.time() - TRAINING_STATUS.get("started_at", time.time()), 1),
                            "msg": msg, "level": "error" if "failed" in msg else "info"})
                del log[:-200]

        results, fitted, split_out = E.run_experiment(
            X, y, task, keys, mode, tuning, manual, progress=prog,
            should_cancel=lambda: TRAINING_STATUS.get("cancel", False), split=split)
        results["target"] = DATASTORE.get("target_column")
        results["finished_at"] = datetime.now().isoformat(timespec="seconds")
        DATASTORE.update({"training_results": results, "fitted_models": fitted,
                          "best_model": fitted[results["best_key"]]})
        TRAINING_STATUS.update({"running": False, "done": True, "error": None, "progress": 1.0,
                                "stage": "Complete", "message": "Training completed"})
    except E.Cancelled:
        TRAINING_STATUS.update({"running": False, "done": True, "error": "Cancelled by user",
                                "message": "Training cancelled"})
    except BaseException as e:      # MemoryError etc. must never leave the UI hanging
        logger.error("Training failed: %s", e, exc_info=True)
        TRAINING_STATUS.update({"running": False, "done": True, "error": str(e) or type(e).__name__,
                                "message": f"Training failed: {e}"[:300]})


@app.route("/train_model", methods=["POST"])
def model_training():
    if TRAINING_STATUS.get("running"):
        return jsonify({"started": False, "error": "Training already in progress."}), 409
    X, y = DATASTORE.get("X_processed"), DATASTORE.get("y_aligned")
    task = DATASTORE.get("task_type")
    if X is None or y is None:
        return jsonify({"error": "Run preprocessing first."}), 400

    cfg = request.get_json(silent=True) or {}
    mode = cfg.get("model_mode", "auto")
    tuning = "auto" if mode == "auto" else cfg.get("tuning_mode", "auto")
    manual = cfg.get("params", {}) or {}
    keys = E.default_models(task) if mode == "auto" else list(cfg.get("models", []))
    keys = [k for k in dict.fromkeys(keys) if k in MODEL_REGISTRY[task]]
    if not keys:
        return jsonify({"error": "Select at least one model."}), 400

    # fail fast on bad manual parameters, before any training starts
    if tuning == "manual":
        try:
            for k in keys:
                E.parse_manual_params(task, k, manual.get(k, {}))
        except ValueError as e:
            return jsonify({"error": str(e)}), 400

    feats = [c for c in DATASTORE.get("selected_features", list(X.columns)) if c in X.columns]
    Xs = X[feats].reset_index(drop=True)
    ys = y.reset_index(drop=True)
    split = DATASTORE.get("split_info")
    TRAINING_STATUS.update({"running": True, "done": False, "cancel": False, "error": None,
                            "current_model": None, "model_index": 0, "completed_models": 0,
                            "total_models": len(keys), "progress": 0, "started_at": time.time(),
                            "heartbeat": time.time(), "stage": "Starting", "log": [],
                            "message": "Starting training...", "tuning": tuning,
                            "models": [{"key": k, "label": MODEL_REGISTRY[task][k]["label"],
                                        "state": "pending", "stage": "Waiting", "detail": ""}
                                       for k in keys]})
    DATASTORE.pop("training_results", None)
    DATASTORE["train_config"] = {"mode": mode, "tuning": tuning, "models": keys,
                                 "params": {k: manual.get(k, {}) for k in keys}}
    threading.Thread(target=_train_worker, args=(Xs, ys, task, keys, mode, tuning, manual, split),
                     daemon=True).start()
    return jsonify({"started": True, "selected_models": len(keys), "tuning": tuning}), 202


@app.route("/api/stop_training", methods=["POST"])
@app.route("/api/cancel_training", methods=["POST"])
def stop_training():
    if TRAINING_STATUS.get("running"):
        TRAINING_STATUS.update({"cancel": True, "message": "Cancelling after the current model finishes..."})
    return jsonify({"success": True})


@app.route("/api/training_status")
def training_status():
    s = {k: v for k, v in TRAINING_STATUS.items()}
    if s.get("started_at"):
        s["elapsed"] = round(time.time() - s["started_at"], 1)
    if s.get("heartbeat"):
        s["since_heartbeat"] = round(time.time() - s["heartbeat"], 1)
    s["has_results"] = DATASTORE.get("training_results") is not None
    return jsonify(_jsonable(s))


# ---------------------------------------------------------------------------
# Results / comparison / report / downloads
# ---------------------------------------------------------------------------
def _need_results():
    res = DATASTORE.get("training_results")
    if not res:
        flash("No training results yet. Train models first.", "error")
        return None
    return res


@app.route("/results")
def results():
    res = _need_results()
    if res is None:
        return redirect(url_for("model_training_ui"))
    best = next(m for m in res["models"] if m["key"] == res["best_key"])
    return render_template("results.html", results=res, best=best, task_type=res["task"],
                           results_json=_jsonable(res))


@app.route("/model_comparison")
def model_comparison_ui():
    res = _need_results()
    if res is None:
        return redirect(url_for("model_training_ui"))
    return render_template("model_comparison.html", results=res, task_type=res["task"],
                           results_json=_jsonable(res))


@app.route("/report")
def report_ui():
    res = _need_results()
    if res is None:
        return redirect(url_for("model_training_ui"))
    return render_template("report.html", results=res, task_type=res["task"],
                           summary=DATASTORE.get("fe_summary") or {},
                           config=DATASTORE.get("train_config") or {},
                           target=DATASTORE.get("target_column"),
                           selection=DATASTORE.get("selection_method", "all features"))


@app.route("/download_report")
def download_report():
    res = _need_results()
    if res is None:
        return redirect(url_for("results"))
    payload = {"target": DATASTORE.get("target_column"), "preprocessing": DATASTORE.get("fe_summary"),
               "config": DATASTORE.get("train_config"), "results": res}
    return Response(json.dumps(_jsonable(payload), indent=2, default=str), mimetype="application/json",
                    headers={"Content-Disposition": f"attachment;filename=automl_report_{datetime.now():%Y%m%d_%H%M%S}.json"})


@app.route("/download_model")
def download_model():
    res = DATASTORE.get("training_results")
    key = request.args.get("model") or (res or {}).get("best_key")
    pipe = (DATASTORE.get("fitted_models") or {}).get(key)
    if pipe is None:
        flash("No trained model available for download.", "error")
        return redirect(url_for("results"))
    buf = io.BytesIO()
    joblib.dump({"pipeline": pipe, "features": res["features"], "task": res["task"],
                 "target": DATASTORE.get("target_column")}, buf)
    buf.seek(0)
    return send_file(buf, as_attachment=True, download_name=f"{key}_pipeline.joblib",
                     mimetype="application/octet-stream")


@app.route("/download_script")
def download_script():
    res = _need_results()
    if res is None:
        return redirect(url_for("results"))
    key = request.args.get("model") or res["best_key"]
    m = next(m for m in res["models"] if m["key"] == key)
    script = E.reproduce_script(res["task"], key, m.get("params", {}), res["features"],
                                DATASTORE.get("target_column"), res["split"], {}, res,
                                best_test=round(m.get("test_score", float("nan")), 4))
    return Response(script, mimetype="text/x-python",
                    headers={"Content-Disposition": f"attachment;filename=reproduce_{key}.py"})


@app.route("/download_processed_data")
def download_processed_data():
    X, y = DATASTORE.get("X_processed"), DATASTORE.get("y_aligned")
    if X is None or y is None:
        flash("No prepared data available.", "warning")
        return redirect(url_for("results"))
    df = X.copy()
    df[DATASTORE.get("target_column") or "target"] = y
    return Response(df.to_csv(index=False), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment;filename=prepared_data_{datetime.now():%Y%m%d_%H%M%S}.csv"})


# ---------------------------------------------------------------------------
# AI assistant (Groq) -- streaming chat + auto pipeline configuration
# ---------------------------------------------------------------------------
def _ai_context(page=""):
    ctx = AI.build_context(DATASTORE, DATASTORE.get("training_results"),
                           DATASTORE.get("train_config"), DATASTORE.get("fe_summary"))
    return ctx + (f"\nThe user is currently on the page: {page}" if page else "")


@app.route("/api/ai/status")
def ai_status():
    return jsonify({"configured": AI.configured()})


@app.route("/api/ai/chat", methods=["POST"])
def ai_chat():
    body = request.get_json(silent=True) or {}
    msgs = [{"role": m["role"], "content": str(m["content"])[:4000]}
            for m in body.get("messages", []) if m.get("role") in ("user", "assistant")]
    if not msgs or msgs[-1]["role"] != "user":
        return jsonify({"error": "No question provided."}), 400
    context = _ai_context(str(body.get("page", ""))[:60])

    def gen():
        try:
            for chunk in AI.stream_chat(msgs, context):
                yield "data: " + json.dumps({"t": chunk}) + "\n\n"
        except Exception as e:
            logger.warning("AI chat failed: %s", e)
            yield "data: " + json.dumps({"error": str(e)[:300]}) + "\n\n"
        yield "data: [DONE]\n\n"

    return Response(gen(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.route("/api/ai/suggest_config", methods=["POST"])
def ai_suggest_config():
    task = DATASTORE.get("task_type")
    if DATASTORE.get("X_processed") is None or not task:
        return jsonify({"error": "Prepare your data first (target + preprocessing)."}), 400
    specs = {k: [{"name": p["name"], "kind": p["kind"], "default": p["default"],
                  "choices": p.get("choices")} for p in E.param_specs(task, k)]
             for k in MODEL_REGISTRY[task]}
    prompt = (
        "Design the training configuration for this dataset. Reply with a JSON object with keys: "
        '"reasoning" (3-6 short sentences: why these models and settings, mentioning dataset size, '
        'feature types, class imbalance/missing values if relevant), "model_mode" ("auto" or "manual"), '
        '"tuning_mode" ("auto" or "manual"), "models" (list of model keys, from the allowed list), '
        '"params" (object: model_key -> {param: value}, only used when tuning_mode is "manual"; use only '
        "the parameters listed below, and only values you are confident help). Prefer manual mode with 3-5 "
        "well-chosen models and tuning_mode auto unless there is a strong reason for hand-set parameters. "
        f"Task: {task}. Allowed models and their parameters: {json.dumps(specs, default=str)[:6000]}")
    try:
        out = AI.complete_json(prompt, _ai_context("model_training"))
    except Exception as e:
        return jsonify({"error": str(e)[:300]}), 502
    keys = [k for k in dict.fromkeys(out.get("models") or []) if k in MODEL_REGISTRY[task]]
    mode = out.get("model_mode") if out.get("model_mode") in ("auto", "manual") else "manual"
    tuning = out.get("tuning_mode") if out.get("tuning_mode") in ("auto", "manual") else "auto"
    if not keys:
        mode, tuning = "auto", "auto"
    params, dropped = {}, []
    if mode == "manual" and tuning == "manual":
        for k in keys:
            good = {}
            for name, val in (out.get("params", {}).get(k) or {}).items():
                try:
                    E.parse_manual_params(task, k, {name: val})
                    good[name] = val
                except ValueError:
                    dropped.append(f"{k}.{name}")
            params[k] = good
    return jsonify({"reasoning": str(out.get("reasoning", ""))[:1500], "model_mode": mode,
                    "tuning_mode": tuning, "models": keys, "params": _jsonable(params),
                    "ignored_invalid": dropped})


@app.route("/api/reset_progress", methods=["POST"])
def reset_progress():
    import automl.state as state
    state.PROCESS_STATUS.update({"progress": 0, "stage": "starting", "operation": "", "message": "",
                                 "done": False, "error": None})
    return jsonify({"status": "reset"})


@app.route("/api/column_stats/<column_name>")
def column_stats(column_name):
    """API endpoint for column statistics."""
    df = DATASTORE.get("current_df")
    if df is None or column_name not in df.columns:
        return jsonify({"error": "Column not found"})

    col_data = df[column_name]
    col_type = detect_column_type(col_data)

    stats = {
        "name":               column_name,
        "type":               col_type,
        "missing_count":      int(col_data.isna().sum()),
        "missing_percentage": float(col_data.isna().mean() * 100),
        "unique_count":       int(col_data.nunique()),
        "sample_values":      col_data.dropna().head(10).tolist()
    }

    if col_type in ["numeric", "numeric_skewed", "numeric_discrete"]:
        numeric_data = safe_numeric_conversion(col_data.dropna())
        if len(numeric_data) > 0:
            stats.update({
                "min":      float(numeric_data.min()),
                "max":      float(numeric_data.max()),
                "mean":     float(numeric_data.mean()),
                "median":   float(numeric_data.median()),
                "std":      float(numeric_data.std()),
                "skewness": float(numeric_data.skew())
            })

    return jsonify(stats)


@app.route("/quick_clean", methods=["POST"])
def quick_clean():
    """Quick cleaning on selected columns — safe, accurate, UI-friendly."""
    try:
        df         = DATASTORE.get("current_df")
        target_col = request.form.get("target_column")

        if df is None or not target_col:
            return jsonify({"success": False, "error": "No dataset or target column selected"})

        df           = df.copy()
        rows_before  = len(df)

        empty_cols = df.columns[df.isna().all()].tolist()
        if empty_cols:
            df.drop(columns=empty_cols, inplace=True)

        df          = df[df[target_col].notna()]
        rows_dropped = rows_before - len(df)

        feature_cols = [c for c in df.columns if c != target_col]

        numeric_cols = df[feature_cols].select_dtypes(include=np.number).columns
        for col in numeric_cols:
            if df[col].isna().any():
                df[col] = df[col].fillna(df[col].median())

        cat_cols = df[feature_cols].select_dtypes(include=["object", "category"]).columns
        for col in cat_cols:
            if df[col].isna().any():
                mode = df[col].mode()
                df[col] = df[col].fillna(mode.iloc[0] if not mode.empty else "missing")

        DATASTORE["cleaned_df"] = df
        DATASTORE["current_df"] = df

        msg = (f"Dropped {rows_dropped} row(s) with missing target values"
               if rows_dropped > 0 else "No rows dropped. Dataset already clean.")

        return jsonify({
            "success":   True,
            "message":   msg,
            "new_shape": f"{df.shape[0]} rows × {df.shape[1]} columns"
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)})


@app.route("/skip_processing")
def skip_processing():
    DATASTORE["processing_complete"] = True
    return redirect(url_for("dataset_overview"))


@app.route("/upload_status", methods=["GET"])
def upload_status():
    status = "complete" if DATASTORE.get("current_df") is not None else "processing"
    return jsonify({"status": status})


@app.route("/progress")
def progress_monitoring():
    status = "complete" if DATASTORE.get("processing_complete") else "processing"
    return jsonify({"status": status})


# NOTE: The old duplicate /model_comparison route was removed.
# The correct route is model_comparison_ui() defined above at line ~886.


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/upload")
def upload():
    return render_template("upload.html")


@app.route("/healthz")
def healthz():
    return jsonify(status="ok")


@app.route("/favicon.ico")
def favicon():
    return '', 204


# ---------------------------------------------------------------------------
# Error handlers
# ---------------------------------------------------------------------------
@app.errorhandler(413)
def too_large(error):
    return render_template("upload.html",
                           error=f"File too large. The limit is {MAX_UPLOAD_MB} MB - upload a sample of your data."), 413


@app.errorhandler(404)
def not_found(error):
    try:
        return render_template("error.html", error="Page not found"), 404
    except Exception:
        return jsonify({"error": "404 - Page not found"}), 404


@app.errorhandler(500)
def internal_error(error):
    try:
        return render_template("error.html", error="Internal server error"), 500
    except Exception:
        return jsonify({"error": "500 - Internal server error"}), 500


# ---------------------------------------------------------------------------
# Entry point (dev only — production uses wsgi.py + gunicorn/waitress)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    app.run()