"""Groq-backed assistant: streaming chat + auto pipeline configuration.

The API key is read from the GROQ_API_KEY environment variable (or a local,
git-ignored .env file). It is never sent to the browser. Only aggregate
metadata (schema, scores, diagnostics) is sent to the model -- no raw rows.
"""
import json
import os

import requests

API_URL = "https://api.groq.com/openai/v1/chat/completions"


def load_env(path):
    """Minimal .env loader (no extra dependency)."""
    if not os.path.exists(path):
        return
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def configured():
    return bool(os.environ.get("GROQ_API_KEY"))


def _model():
    return os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")


SYSTEM = """You are the built-in ML mentor of an AutoML web platform (scikit-learn, leak-free pipelines:
split first, preprocessing fitted on train rows only, models ranked by cross-validation, test set scored once).
Answer using ONLY the project context given below plus general ML knowledge. Never invent numbers; quote the
real ones. Be concrete and concise: short paragraphs, bullet lists, **bold** for key terms. When suggesting
hyperparameters use real scikit-learn parameter names. If there are no results yet, say so and guide the user
through the next step. If every model is near the dummy baseline, say the data lacks signal instead of
suggesting more tuning."""


def build_context(ds, results, config, fe_summary):
    ctx = {"stage": "results" if results else ("preprocessed" if ds.get("X_processed") is not None
                                                else ("target_selected" if ds.get("task_type") else "no_target"))}
    if ds.get("task_type"):
        ctx["task"] = ds["task_type"]
        ctx["target"] = ds.get("target_column")
    X = ds.get("X_processed") if ds.get("X_processed") is not None else ds.get("X_original")
    if X is not None:
        ctx["n_rows"] = int(len(X))
        ctx["features"] = {c: ("numeric" if str(X[c].dtype) not in ("object", "str", "category") and
                               X[c].dtype.kind in "iuf" else "categorical") for c in list(X.columns)[:60]}
        miss = X.isna().mean()
        ctx["columns_with_missing"] = {c: round(float(v), 3) for c, v in miss[miss > 0].items()}
    if fe_summary:
        ctx["preprocessing"] = {k: fe_summary.get(k) for k in
                                ("n_numeric", "n_categorical", "dropped_columns", "notes", "split")}
    if config:
        ctx["last_training_config"] = config
    if results:
        ctx["primary_metric"] = results["primary_metric"]
        ctx["split"] = results["split"]
        ctx["baseline"] = results["baseline"]
        ctx["warnings"] = results.get("warnings")
        ctx["recommendations"] = results.get("recommendations")
        ctx["best_model"] = results["best_key"]
        ctx["learning_curve_advice"] = (results.get("learning_curve") or {}).get("advice")
        ctx["top_features"] = [(f["feature"], round(f["importance"], 4))
                               for f in (results.get("feature_importance") or [])[:8]]
        ctx["models"] = [{
            "model": m["label"], "status": m["status"], "error": m.get("error"),
            **({"cv_mean": round(m["cv_mean"], 4), "cv_std": round(m["cv_std"], 4),
                "train": round(m["train_score"], 4), "test": round(m["test_score"], 4),
                "fit": m["diagnosis"]["status"], "gap": round(m["diagnosis"]["gap"], 4),
                "params": m.get("params"), "seconds": m["fit_time"]} if m["status"] == "ok" else {})}
            for m in results["models"]]
    return json.dumps(ctx, default=str)[:12000]


def stream_chat(messages, context):
    """Yield text chunks from Groq. Raises RuntimeError with a readable message on failure."""
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY is not configured on the server.")
    payload = {
        "model": _model(), "stream": True, "temperature": 0.4, "max_completion_tokens": 1800,
        "reasoning_effort": "low",
        "messages": [{"role": "system", "content": SYSTEM + "\n\nPROJECT CONTEXT (JSON):\n" + context}]
                    + messages[-12:],
    }
    r = requests.post(API_URL, json=payload, stream=True, timeout=60,
                      headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    if r.status_code != 200:
        try:
            msg = r.json()["error"]["message"]
        except Exception:
            msg = r.text[:200]
        raise RuntimeError(f"Groq error {r.status_code}: {msg}")
    r.encoding = "utf-8"   # requests assumes Latin-1 for event streams -> mojibake
    for raw in r.iter_lines(decode_unicode=True):
        if not raw or not raw.startswith("data:"):
            continue
        data = raw[5:].strip()
        if data == "[DONE]":
            break
        try:
            delta = json.loads(data)["choices"][0]["delta"]
        except Exception:
            continue
        if delta.get("content"):
            yield delta["content"]


def complete_json(prompt, context):
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY is not configured on the server.")
    payload = {
        "model": _model(), "temperature": 0.2, "max_completion_tokens": 2500, "reasoning_effort": "low",
        "response_format": {"type": "json_object"},
        "messages": [{"role": "system", "content": SYSTEM + "\n\nPROJECT CONTEXT (JSON):\n" + context},
                     {"role": "user", "content": prompt}],
    }
    r = requests.post(API_URL, json=payload, timeout=90,
                      headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    if r.status_code != 200:
        try:
            msg = r.json()["error"]["message"]
        except Exception:
            msg = r.text[:200]
        raise RuntimeError(f"Groq error {r.status_code}: {msg}")
    return json.loads(r.json()["choices"][0]["message"]["content"])
