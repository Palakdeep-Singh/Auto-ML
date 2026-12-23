# Dataset profiling / EDA helpers (training code lives in automl/engine.py).
import warnings, io, base64, json, math, time
import numpy as np, pandas as pd
from pandas.api.types import is_numeric_dtype, is_string_dtype
from datetime import datetime

def safe_numeric_conversion(series):
    """OPTIMIZED numeric conversion - Much faster"""
    if is_numeric_dtype(series):
        return series

    # For very large series, sample first to determine pattern
    if len(series) > 10000:
        sample = series.dropna().head(1000)
        if len(sample) > 0:
            # Check patterns in sample
            sample_str = sample.astype(str)
            has_percent = sample_str.str.contains('%', regex=False).any()
            has_currency = sample_str.str.contains(r'[$€£]', regex=True).any()
            has_commas = sample_str.str.contains(',', regex=False).any()

            if has_percent or has_currency or has_commas:
                # Apply cleaning to entire series
                cleaned = series.astype(str)
                if has_percent:
                    cleaned = cleaned.str.replace('%', '', regex=False)
                if has_currency:
                    cleaned = cleaned.str.replace(r'[$€£]', '', regex=True)
                if has_commas:
                    cleaned = cleaned.str.replace(',', '', regex=False)
                cleaned = cleaned.str.strip()
                return pd.to_numeric(cleaned, errors='coerce')

    # Fast path for most cases
    return pd.to_numeric(series, errors='coerce')

def detect_column_type(series):
    """OPTIMIZED column type detection - Sample based for speed"""
    # Handle empty series
    if len(series) == 0:
        return "empty"

    # Sample for large datasets
    sample_size = min(1000, len(series))
    if len(series) > sample_size:
        sample = series.sample(n=sample_size, random_state=42)
    else:
        sample = series

    non_null = sample.dropna()
    if len(non_null) == 0:
        return "empty"

    # Check unique values in sample
    unique_vals = non_null.nunique()

    # Fast checks
    if unique_vals == 2:
        # FIX: Check if values are actually 0 and 1
        unique_values = non_null.unique()
        if set(unique_values) == {0, 1} or set(unique_values) == {0.0, 1.0}:
            return "binary"
        else:
            return "categorical"

    # For large datasets, use faster checks
    if len(series) > 5000:
        # Check if it's numeric by trying conversion on sample
        numeric_sample = pd.to_numeric(non_null, errors='coerce')
        numeric_ratio = numeric_sample.notna().mean()

        if numeric_ratio > 0.8:
            if unique_vals <= 15:
                return "numeric_low_cardinality"
            elif unique_vals <= 50:
                return "numeric_discrete"
            else:
                return "numeric"
        else:
            if unique_vals <= 20:
                return "categorical"
            else:
                return "categorical_high_cardinality"

    # Original logic for smaller datasets
    if unique_vals <= 15:
        numeric = safe_numeric_conversion(non_null)
        # FIX: Use .all() for boolean check
        if numeric.notna().mean() > 0.9 and numeric.nunique() <= 15:
            if numeric.nunique() <= 5:
                return "ordinal"
            else:
                return "numeric_low_cardinality"
        return "categorical"

    numeric = safe_numeric_conversion(non_null)
    if numeric.notna().mean() > 0.9:
        if numeric.nunique() <= 50:
            return "numeric_discrete"
        else:
            skew_val = numeric.skew()
            if abs(skew_val) > 1:
                return "numeric_skewed"
            else:
                return "numeric"

    # Quick datetime check
    if len(non_null) > 0:
        try:
            pd.to_datetime(non_null.head(10), errors='raise')
            return "datetime"
        except:
            pass

    if unique_vals > 100:
        return "categorical_high_cardinality"

    return "categorical"

def generate_eda_report(df):
    """Comprehensive EDA report with JSON serializable types"""
    report = {
        "overview": {
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "memory_usage": float(df.memory_usage(deep=True).sum() / 1024 / 1024),  # MB
            "duplicate_rows": int(df.duplicated().sum()),
            "total_missing": int(df.isnull().sum().sum()),
            "missing_percentage": float(df.isnull().sum().sum() / (df.shape[0] * df.shape[1]) * 100)
        },
        "columns": {}
    }

    for col in df.columns:
        col_data = df[col]
        col_type = detect_column_type(col_data)

        column_info = {
            "type": col_type,
            "non_null": int(col_data.notna().sum()),
            "null_count": int(col_data.isna().sum()),
            "null_percentage": float(col_data.isna().sum() / len(col_data) * 100),
            "unique_values": int(col_data.nunique()),
            "sample_values": [str(val) for val in col_data.dropna().head(5).tolist()] if col_data.nunique() > 1 else [str(col_data.iloc[0])]
        }

        # Type-specific statistics (convert numpy types to Python types)
        if col_type in ["numeric", "numeric_skewed", "numeric_discrete", "numeric_low_cardinality"]:
            numeric = safe_numeric_conversion(col_data.dropna())
            if len(numeric) > 0:
                column_info.update({
                    "min": float(numeric.min()),
                    "max": float(numeric.max()),
                    "mean": float(numeric.mean()),
                    "median": float(numeric.median()),
                    "std": float(numeric.std()),
                    "skewness": float(numeric.skew()),
                    "kurtosis": float(numeric.kurtosis()),
                    "q1": float(numeric.quantile(0.25)),
                    "q3": float(numeric.quantile(0.75)),
                    "iqr": float(numeric.quantile(0.75) - numeric.quantile(0.25))
                })

        elif col_type in ["categorical", "binary", "ordinal"]:
            value_counts = col_data.value_counts().head(10)
            # Convert to regular Python dict with string keys
            column_info["top_values"] = {str(k): int(v) for k, v in value_counts.to_dict().items()}
            column_info["value_counts_total"] = int(len(value_counts))

        report["columns"][str(col)] = column_info

    return report

def _plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import seaborn as sns
    return plt, sns


def create_visualizations(df, target_col=None):
    """Generate comprehensive visualizations"""
    plt, sns = _plt()
    viz_data = {}

    # 1. Missing values heatmap
    fig_missing = plt.figure(figsize=(12, 6))
    sns.heatmap(df.isnull().iloc[:, :60], cbar=False, cmap='viridis', yticklabels=False)
    plt.title("Missing Values Heatmap")
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=80)
    plt.close(fig_missing)
    buf.seek(0)
    viz_data["missing_heatmap"] = base64.b64encode(buf.read()).decode('utf-8')

    # 2. Distribution plots for numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = numeric_cols[:12]          # keep charts readable and fast

    if numeric_cols:
        n_cols = min(4, len(numeric_cols))
        n_rows = math.ceil(len(numeric_cols) / n_cols)

        fig_dist, axes = plt.subplots(n_rows, n_cols, figsize=(16, n_rows * 3.2), squeeze=False)
        axes = axes.flatten()

        for idx, col in enumerate(numeric_cols):
            if idx < len(axes):
                axes[idx].hist(df[col].dropna().values, bins=30, color='#2563eb', alpha=.85, edgecolor='white', linewidth=.3)
                axes[idx].set_title(f'{col} Distribution')
                axes[idx].tick_params(axis='x', rotation=45)

        # Hide empty subplots
        for idx in range(len(numeric_cols), len(axes)):
            axes[idx].set_visible(False)

        plt.tight_layout()
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=80)
        plt.close(fig_dist)
        buf.seek(0)
        viz_data["distributions"] = base64.b64encode(buf.read()).decode('utf-8')

    # 3. Correlation heatmap if multiple numeric columns
    if len(numeric_cols) > 1:
        fig_corr = plt.figure(figsize=(12, 10))
        corr_matrix = df[numeric_cols].corr()
        sns.heatmap(corr_matrix, annot=len(numeric_cols) <= 12, fmt='.2f', cmap='coolwarm',
                   center=0, square=True, cbar_kws={"shrink": 0.8})
        plt.title("Correlation Heatmap")
        plt.tight_layout()

        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=80)
        plt.close(fig_corr)
        buf.seek(0)
        viz_data["correlation"] = base64.b64encode(buf.read()).decode('utf-8')

    # 4. Box plots for outliers
    if numeric_cols:
        fig_box = plt.figure(figsize=(15, 6))
        df_numeric = df[numeric_cols].select_dtypes(include=[np.number])
        df_melted = pd.melt(df_numeric)
        sns.boxplot(x='variable', y='value', data=df_melted)
        plt.title("Box Plots (Check for Outliers)")
        plt.xticks(rotation=45)
        plt.tight_layout()

        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=80)
        plt.close(fig_box)
        buf.seek(0)
        viz_data["boxplots"] = base64.b64encode(buf.read()).decode('utf-8')

    # 5. Target vs features if target provided
    if target_col and target_col in df.columns:
        if is_numeric_dtype(df[target_col]):
            # Scatter plots with top correlated features
            corr_with_target = df.corr()[target_col].abs().sort_values(ascending=False)
            top_features = corr_with_target.index[1:4]  # Top 3 excluding target itself

            if len(top_features) > 0:
                fig_target, axes = plt.subplots(1, len(top_features), figsize=(15, 4))
                if len(top_features) == 1:
                    axes = [axes]

                for idx, feature in enumerate(top_features):
                    if feature in df.columns:
                        axes[idx].scatter(df[feature], df[target_col], alpha=0.5)
                        axes[idx].set_xlabel(feature)
                        axes[idx].set_ylabel(target_col)
                        axes[idx].set_title(f'{feature} vs {target_col}')

                plt.tight_layout()
                buf = io.BytesIO()
                plt.savefig(buf, format='png', dpi=80)
                plt.close(fig_target)
                buf.seek(0)
                viz_data["target_relationships"] = base64.b64encode(buf.read()).decode('utf-8')

    return viz_data

def get_column_analysis(df):
    """Generate analysis for each column to display in target selection"""
    column_analysis = []

    for col in df.columns:
        # Start with is_index as False (most columns aren't index columns)
        is_index_column = False

        # Only very specific cases should be marked as index
        col_lower = str(col).lower()

        # Check for pandas default index columns (very specific patterns)
        if (col_lower in ['unnamed: 0', 'unnamed_0', 'index'] or
            (col_lower.startswith('unnamed:') and 'index' in col_lower)):
            is_index_column = True
        # Check for sequential integer columns ONLY if it's exactly 0,1,2,... or 1,2,3,...
        elif df[col].dtype in ['int64', 'int32', 'int'] and len(df) > 10:
            try:
                non_null = df[col].dropna()
                if len(non_null) > 0:
                    # Check if it's perfectly sequential from 0 or 1
                    sorted_vals = non_null.sort_values().reset_index(drop=True)
                    if len(sorted_vals) > 5:
                        # Create expected sequence
                        first_val = int(sorted_vals.iloc[0])
                        expected = pd.Series(range(first_val, first_val + len(sorted_vals)))

                        # Check if matches perfectly
                        if sorted_vals.reset_index(drop=True).equals(expected):
                            is_index_column = True
            except:
                pass

        col_type = detect_column_type(df[col])
        unique_count = df[col].nunique()
        missing_pct = df[col].isna().mean() * 100

        # Check for zero-inflation for numeric columns - FIX: Use .all() or .any()
        is_zero_inflated = False
        zero_percentage = 0
        if col_type in ["numeric", "numeric_skewed", "numeric_discrete", "numeric_low_cardinality"]:
            # FIX: Convert to numeric first, then check zeros
            numeric_series = pd.to_numeric(df[col], errors='coerce')
            zero_mask = numeric_series == 0
            # FIX: Use .any() to check if there are any zeros, not the series itself
            if zero_mask.any():
                zero_percentage = zero_mask.mean() * 100
                if zero_percentage > 30 and zero_percentage < 95:
                    is_zero_inflated = True

        # Don't suggest index columns
        suggested = False
        reason = ""

        # FIX: Use proper boolean comparisons
        if not is_index_column and missing_pct < 30:
            if is_zero_inflated:
                # Suggest for zero-inflated modeling
                non_zero = df[col][df[col] != 0]
                # FIX: Check length properly
                if len(non_zero) > 50 and non_zero.nunique() > 5:
                    suggested = True
                    reason = f"Good for zero-inflated modeling ({zero_percentage:.1f}% zeros)"

            elif col_type in ["numeric", "numeric_skewed", "numeric_discrete", "numeric_low_cardinality"] and unique_count > 10:
                suggested = True
                reason = "Good for regression (continuous numeric)"

            elif col_type == "binary" and unique_count == 2:
                suggested = True
                reason = "Good for binary classification"

            elif col_type == "categorical" and 2 <= unique_count <= 20:
                suggested = True
                reason = f"Good for classification ({unique_count} classes)"

            elif col_type == "ordinal" and 3 <= unique_count <= 10:
                suggested = True
                reason = "Good for ordinal classification/regression"

        column_analysis.append({
            "name": col,
            "type": col_type,
            "unique": unique_count,
            "missing": f"{missing_pct:.1f}%",
            "suggested": suggested,
            "reason": reason,
            "is_index": is_index_column,
            "is_zero_inflated": is_zero_inflated,
            "zero_percentage": f"{zero_percentage:.1f}%" if is_zero_inflated else "0%"
        })

    # Sort by suggested first, then by type
    column_analysis.sort(key=lambda x: (
        not x["suggested"],
        not x["is_zero_inflated"],
        x["type"] != "numeric",
        x["name"]
    ))

    return column_analysis
