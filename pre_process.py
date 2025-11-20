import fireducks.pandas as pd
import numpy as np
import missingno as msno
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor,RandomForestClassifier
from docloader import get_data
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import GridSearchCV
from xgboost import XGBRegressor,XGBClassifier
import random

import argparse
import os
import sys


import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ensure browser renderer
import plotly.io as pio

pio.renderers.default = "browser"

def _plot_missingness(df, name="DataFrame"):
    """
    Visualize missing data with Plotly.
    - Always shows stacked bar chart.
    - If 2+ columns, also shows lower-triangle heatmap.
    - Horizontal colorbar beneath heatmap, padded via ypad.
    """
    import numpy as _np

    total_rows = df.shape[0]
    cols = list(df.columns)

    # pure‐Python counts
    missing_counts = [sum(1 for v in df[c] if pd.isna(v)) for c in cols]
    present_counts = [total_rows - m for m in missing_counts]

    # decide subplots
    if len(cols) > 1:
        fig = make_subplots(
            rows=1, cols=2,
            column_widths=[0.4, 0.6],
            subplot_titles=(
                f"{name}: Missing vs Present",
                f"{name}: Missingness Correlation (lower triangle)"
            )
        )
    else:
        fig = make_subplots(rows=1, cols=1)

    # bar chart
    fig.add_trace(go.Bar(
        x=cols, y=missing_counts, name="Missing", marker_color="crimson"
    ), row=1, col=1)
    fig.add_trace(go.Bar(
        x=cols, y=present_counts, name="Present", marker_color="teal"
    ), row=1, col=1)

    if len(cols) > 1:
        # compute correlation via pandas
        corr_pd = df.isnull().astype("int64").to_pandas().corr()
        z = corr_pd.to_numpy()
        # mask upper triangle
        mask = _np.triu_indices(len(cols), k=1)
        z[mask] = None

        # main heatmap (no colorbar)
        fig.add_trace(go.Heatmap(
            z=z, x=cols, y=cols, colorscale="Viridis", showscale=False
        ), row=1, col=2)

        # dummy heatmap just to carry a horizontal colorbar padded below
        fig.add_trace(go.Heatmap(
            z=[[0,1]], x=[0,1], y=[0,1], colorscale="Viridis",
            showscale=True,
            colorbar=dict(
                orientation="h",
                x=0.75, y=-0.8,    # move down
                xanchor="center",
                thickness=20,
                len=0.5
            )
        ), row=1, col=2)

    fig.update_layout(
        title_text=f"Missingness Overview: {name}",
        barmode="stack",
        height=500,
        legend=dict(x=1.02, y=1.0),
        margin=dict(t=80, b=100)
    )
    fig.update_xaxes(tickangle=45, row=1, col=1)
    if len(cols) > 1:
        fig.update_xaxes(tickangle=45, row=1, col=2)
    fig.show()


def identify_NaN(df_or_dict):
    """
    Clean missing values and enforce inferred dtypes:
      - Standardize missing → NaN
      - Infer dtype for object columns, mark invalid entries as NaN
      - Report per-column Original missing, Invalid data, Total NaNs
      - Drop rows where all values are NaN
      - If rows with any NaN are <5% of data, drop those rows
      - Wrap missingness plots in try/except
    """
    import numpy as _np
    import pandas as _pd
    import fireducks.pandas as pd

    def clean_dataframe(df, label="DataFrame"):
        print(f"\n🔍 Cleaning Report for: {label}")
        try:
            _plot_missingness(df, name=label)
        except Exception as e:
            print(f"[INFO] Couldn't show missingness plots: {e}\n")

        summary = []
        for col in df.columns:
            series = df[col]
            orig_missing = int(series.isna().sum())
            invalid_data = 0

            if series.dtype == 'object':
                opt_dtype = _infer_optimal_dtype(series)
                print(f"Column '{col}' inferred dtype: {opt_dtype}")

                if opt_dtype in ('int', 'float'):
                    coerced = pd.to_numeric(series, errors='coerce')
                    mask = coerced.isna() & series.notna()
                    bad_idx = mask[mask].index
                    invalid_data = len(bad_idx)
                    if invalid_data:
                        df.loc[bad_idx, col] = _np.nan
                        print(f"  → Marked {invalid_data} non-numeric values in '{col}' as NaN")
                    df[col] = pd.to_numeric(df[col], errors='coerce').astype(opt_dtype)

                else:
                    def looks_numeric(x):
                        try:
                            float(x)
                            return True
                        except:
                            return False
                    mask = series.dropna().astype(str).map(looks_numeric)
                    bad_idx = mask[mask].index
                    invalid_data = len(bad_idx)
                    if invalid_data:
                        df.loc[bad_idx, col] = _np.nan
                        print(f"  → Marked {invalid_data} numeric-like strings in '{col}' as NaN")

                total_nans = int(df[col].isna().sum())

            else:
                opt_dtype = str(series.dtype)
                total_nans = orig_missing

            summary.append({
                'Column':           col,
                'Optimal Dtype':    opt_dtype,
                'Original missing': orig_missing,
                'Invalid data':     invalid_data,
                'Total NaNs':       total_nans
            })

        report_df = _pd.DataFrame(summary)
        print("\n📋 Missing Value Summary:")
        print(report_df.to_string(index=False))

        # Drop rows where all columns are NaN
        before = len(df)
        df = df.dropna(how='all')
        dropped_all = before - len(df)
        print(f"\nDropped {dropped_all} rows with all NaNs.")

        # If rows with any NaN are <5%, drop them
        if len(df):
            mask_any = df.isna().any(axis=1)
            frac = mask_any.sum() / len(df)
            if 0 < frac < 0.05:
                before2 = len(df)
                df = df.dropna()
                dropped_any = before2 - len(df)
                print(f"Dropped {dropped_any} rows with any NaN (<5% of data).")
            else:
                pct = frac * 100
                print(f"Retained rows with NaNs ({pct:.1f}% of data).")

        print(f"\nFinal shape: {df.shape}\n")
        return df

    if isinstance(df_or_dict, dict):
        return {k: clean_dataframe(v, label=k) for k, v in df_or_dict.items()}
    else:
        return clean_dataframe(df_or_dict)

def _infer_optimal_dtype(series, n_trials=5, frac=0.2):
    """
    Infer optimal dtype ('int', 'float', or 'string') by sampling row values
    and majority‐voting, without using regex.
    """
    row_votes = []

    # Drop nulls and cast to string
    raw = series.dropna().to_pandas().astype(str)
    if raw.empty:
        return 'string'

    for _ in range(n_trials):
        sample = raw.sample(frac=frac, random_state=random.randint(0, 2**32 - 1))
        for val in sample:
            # Try int
            try:
                iv = int(val)
                # But reject values like "1.0" -> int( "1.0" ) would error
                if str(iv) == val:
                    row_votes.append('int')
                    continue
            except ValueError:
                pass

            # Try float
            try:
                fv = float(val)
                # Accept floats only if their string form matches (e.g. "3.14")
                if str(fv) == val or str(fv).rstrip('0').rstrip('.') == val:
                    row_votes.append('float')
                    continue
            except ValueError:
                pass

            # Otherwise a non‑numeric string
            row_votes.append('string')

    # Majority vote
    if not row_votes:
        return 'string'
    return Counter(row_votes).most_common(1)[0][0]


def _custom_label_encode_continuous(series):
    """
    Continuous label encoding for nominal columns:
      - Extract (freq, length, ordsum)
      - Scale each dimension to [0,1]
      - Reduce via PCA to one continuous code
    """
    # Convert FireDucks Series to pandas Series
    pd_series = series.to_pandas().astype(str).fillna("")
    counts = pd_series.value_counts().to_dict()
    freqs = pd_series.map(lambda v: counts.get(v, 0))
    lengths = pd_series.map(len)
    ordsums = pd_series.map(lambda v: sum(ord(ch) for ch in v.lower()))
    mat = np.vstack([freqs, lengths, ordsums]).T
    scaler = MinMaxScaler()
    mat_scaled = scaler.fit_transform(mat)
    pca = PCA(n_components=1)
    embed = pca.fit_transform(mat_scaled).flatten()
    return pd.Series(embed, index=series.index)

def classify_missingness(df):
    """
    Classify missingness into MCAR, MAR, MNAR based on max missingness correlation thresholds.
    """
    print("\n🔍 Classifying Missingness Types...")
    df_pd = df.to_pandas()
    missing_cols = [c for c in df_pd.columns if df_pd[c].isna().any()]
    mcar, mar, mnar = [], [], []
    for col in missing_cols:
        mask = df_pd[col].isna().astype(int)
        corrs = [abs(mask.corr(df_pd[o])) for o in df_pd.columns
                 if o != col and pd.api.types.is_numeric_dtype(df_pd[o])]
        max_corr = max([c for c in corrs if not np.isnan(c)], default=0)
        if max_corr < 0.1:
            mcar.append(col)
        elif max_corr <= 0.3:
            mar.append(col)
        else:
            mnar.append(col)
    result = {'MCAR': tuple(mcar), 'MAR': tuple(mar), 'MNAR': tuple(mnar)}
    print(f"Missingness classification: {result}")
    return result

def impute_mcar_mar(
    df,
    miss_dict,
    random_impute=False,
    nn_window=None,
    force_missing_forest=False,
    n_trees=100,
    max_depth=None,
    xgb_reg_alpha=0.0,
    xgb_reg_lambda=1.0,
    tune=False
):
    """
    Impute missing values:
      - MCAR: median/mode/random (global or local window)
      - MAR: hybrid MissingForest; or, if forced, apply to all missing.
    """
    df_imp = df.copy()

    def _impute_col(col, strategy, window=None):
        # same as before…
        if window and strategy in ('median','mode','random'):
            arr = col.to_numpy()
            for i in range(len(arr)):
                if pd.isna(arr[i]):
                    lo, hi = max(0, i-window), min(len(arr), i+window+1)
                    win = pd.Series(arr[lo:hi]).dropna()
                    if win.empty: continue
                    if strategy=='median':
                        arr[i] = win.median()
                    elif strategy=='mode':
                        arr[i] = win.mode().iloc[0]
                    else:
                        arr[i] = win.sample(1).iloc[0]
            return pd.Series(arr, index=col.index)
        if strategy == 'median':
            return col.fillna(col.median())
        if strategy == 'mode':
            return col.fillna(col.mode().iloc[0])
        vals = col.dropna().to_list()
        return col.apply(lambda x: random.choice(vals) if pd.isna(x) else x)

    # Decide which columns to treat as MCAR vs MAR
    if force_missing_forest:
        mcar_cols, mar_cols = [], miss_dict.get('MCAR', []) + miss_dict.get('MAR', [])
    else:
        mcar_cols, mar_cols = miss_dict.get('MCAR', []), miss_dict.get('MAR', [])

    # 1) MCAR
    for col in mcar_cols:
        strat = 'random' if random_impute else ('median' if pd.api.types.is_numeric_dtype(df_imp[col]) else 'mode')
        print(f"[MCAR] Imputing '{col}' with {strat} (window={nn_window})")
        df_imp[col] = _impute_col(df_imp[col], strat, window=nn_window)

    # 2) MAR
    for col in mar_cols:
        print(f"[MAR] Imputing '{col}' via hybrid MissingForest")

        train = df_imp[df_imp[col].notna()].copy()
        test_idx = df_imp[col].isna()
        X_train = train.drop(columns=[col])
        y_train = train[col]
        X_test = df_imp.loc[test_idx].drop(columns=[col])

        # Encode object predictors
        for c in X_train.columns:
            if pd.api.types.is_object_dtype(X_train[c]):
                X_train[c] = _custom_label_encode_continuous(X_train[c])
                X_test[c] = _custom_label_encode_continuous(X_test[c])

        # Classification vs Regression
        if pd.api.types.is_object_dtype(y_train):
            le = LabelEncoder()
            y_enc = le.fit_transform(y_train.astype(str))
            problem = "classification"
        else:
            y_enc = y_train.astype(float)
            problem = "regression"
            # Determine decimal precision of original y
            str_vals = train[col].dropna().astype(str)
            decs = []
            for v in str_vals:
                if '.' in v:
                    decs.append(len(v.split('.')[-1]))
            precision = max(decs) if decs else 0

        # Build base estimators
        if problem == "classification":
            rf = RandomForestClassifier(criterion="gini", n_jobs=-1)
            xgb = XGBClassifier(eval_metric="mlogloss", n_jobs=-1)
        else:
            rf = RandomForestRegressor(criterion="squared_error", n_jobs=-1)
            xgb = XGBRegressor(objective="reg:squarederror", n_jobs=-1)

        # Hyperparameter tuning if requested
        if tune:
            print("  ↪ Running grid search to tune hyperparameters...")
            # RF grid
            rf_grid = {
                'n_estimators': [n_trees//2, n_trees, n_trees*2],
                'max_depth': [max_depth, max_depth or 10, max_depth or 20]
            }
            rf = GridSearchCV(rf, rf_grid, cv=3, n_jobs=-1).fit(X_train, y_enc).best_estimator_
            # XGB grid
            xgb_grid = {
                'n_estimators': [n_trees//2, n_trees, n_trees*2],
                'max_depth': [max_depth, max_depth or 10, max_depth or 20],
                'reg_alpha': [xgb_reg_alpha, xgb_reg_alpha*10],
                'reg_lambda': [xgb_reg_lambda, xgb_reg_lambda*10]
            }
            xgb = GridSearchCV(xgb, xgb_grid, cv=3, n_jobs=-1).fit(X_train, y_enc).best_estimator_
            print(f"  ↪ RF best params: {rf.get_params()}")
            print(f"  ↪ XGB best params: {xgb.get_params()}")

        else:
            # Use provided hyperparams directly
            rf.set_params(n_estimators=n_trees, max_depth=max_depth)
            xgb.set_params(
                n_estimators=n_trees,
                max_depth=max_depth,
                reg_alpha=xgb_reg_alpha,
                reg_lambda=xgb_reg_lambda
            )
            rf.fit(X_train, y_enc)
            xgb.fit(X_train, y_enc)

        # Predict
        if problem == "classification":
            probs = (rf.predict_proba(X_test) + xgb.predict_proba(X_test)) / 2
            preds = le.inverse_transform(probs.argmax(axis=1))
        else:
            preds_raw = (rf.predict(X_test) + xgb.predict(X_test)) / 2
            # Round to original precision
            preds = np.round(preds_raw, precision)

        df_imp.loc[test_idx, col] = preds
        print(f"  → filled {len(preds)} values in '{col}'")

    return df_imp


def rm_outlier_univar(df, alpha=0.1, tail='both', ind_col=None):
    """
    Remove univariate outliers based on percentile bounds for continuous & nominal features,
    excluding any identifier/index column (ind_col).

    Parameters:
        df : DataFrame
        alpha : float
            Total proportion to trim (if tail=='both', we trim α/2 from each tail;
            if tail=='left', we trim α from the lower tail;
            if tail=='right', we trim α from the upper tail).
        tail : str
            One of 'both', 'left', 'right' to choose which tails to trim.
        ind_col : str or list of str, optional
            Column name(s) to ignore for outlier removal.
    """
    df_clean = df.copy()
    if ind_col:
        ind_col=[c.lower() for c in ind_col]
    exclude_cols = set(ind_col if isinstance(ind_col, (list,tuple)) else [ind_col]) if ind_col else set()

    def _get_bounds(series):
        arr = series.to_numpy()
        if tail == 'both':
            return np.quantile(arr, [alpha/2, 1 - alpha/2])
        elif tail == 'left':
            return np.quantile(arr, [alpha, 1.0])
        elif tail == 'right':
            return np.quantile(arr, [0.0, 1 - alpha])
        else:
            raise ValueError(f"Unknown tail option: {tail}")

    # Continuous numeric cols
    for col in df_clean.select_dtypes(include=[np.number]).columns:
        if col.lower() in exclude_cols:
            continue
        series = df_clean[col].dropna()
        low, high = _get_bounds(series)
        before = len(df_clean)
        mask = ((df_clean[col] >= low) & (df_clean[col] <= high)) | df_clean[col].isna()
        df_clean = df_clean[mask]
        print(f"Removed {before - len(df_clean)} outliers from '{col}' using tail='{tail}', alpha={alpha}")

    # Nominal object-like cols
    for col in df_clean.select_dtypes(include=['object']).columns:
        if col.lower() in exclude_cols:
            continue
        encoded = _custom_label_encode_continuous(df_clean[col])
        low, high = _get_bounds(encoded)
        before = len(df_clean)
        mask = ((encoded >= low) & (encoded <= high)) | encoded.isna()
        df_clean = df_clean[mask]
        print(f"Removed {before - len(df_clean)} outliers from encoded '{col}' using tail='{tail}', alpha={alpha}")

    return df_clean

def main():
    parser = argparse.ArgumentParser(
        description="Preprocess data: clean, impute (MCAR/MAR), and remove outliers."
    )
    parser.add_argument('--file_path', required=True, help='Input file')
    parser.add_argument('--sheet_name', default=None, help='Spreadsheet sheet name')
    parser.add_argument('--random_impute', action='store_true',
                        help='MCAR: use random sampling instead of median/mode')
    parser.add_argument('--nn', type=int, default=None,
                        help='Window size for local MCAR imputation')
    parser.add_argument('--f_missing_forest', action='store_true',
                        help='Force hybrid MissingForest on ALL missing')
    parser.add_argument('--tune', action='store_true',
                        help='Perform grid search hyperparameter tuning for RF + XGB')
    parser.add_argument('--n_trees', type=int, default=100, help='Number of trees')
    parser.add_argument('--max_depth', type=int, default=None, help='Max tree depth')
    parser.add_argument('--xgb_reg_alpha', type=float, default=0.0,
                        help='XGB L1 regularization')
    parser.add_argument('--xgb_reg_lambda', type=float, default=1.0,
                        help='XGB L2 regularization')
    parser.add_argument('--output_dir', default='preprocessed_output',
                        help='Directory for cleaned CSVs')
    parser.add_argument('--index_col_name', nargs='*', default=[],
                        help='Columns to skip for outlier removal')
    parser.add_argument('--alpha', type=float, default=0.1,
                        help='Outlier trimming proportion')
    parser.add_argument('--tail', choices=['both','left','right'], default='both',
                        help='Which tail(s) to trim')

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    try:
        data = get_data(args.file_path, sheet_name=args.sheet_name)
    except Exception as e:
        print(f"[ERROR] Loading data failed: {e}")
        sys.exit(1)

    cleaned = identify_NaN(data)
    dfs = cleaned if isinstance(cleaned, dict) else {'data': cleaned}

    for name, df in dfs.items():
        print(f"[INFO] Table: {name}")
        miss_map = classify_missingness(df)
        df_imp = rm_outlier_univar(
            df,
            alpha=args.alpha,
            tail=args.tail,
            ind_col=args.index_col_name
        )
        df_final = impute_mcar_mar(
            df_imp,
            miss_map,
            random_impute=args.random_impute,
            nn_window=args.nn,
            force_missing_forest=args.f_missing_forest,
            tune=args.tune,
            n_trees=args.n_trees,
            max_depth=args.max_depth,
            xgb_reg_alpha=args.xgb_reg_alpha,
            xgb_reg_lambda=args.xgb_reg_lambda
        )
        base = os.path.splitext(os.path.basename(args.file_path))[0]
        out_file = os.path.join(
            args.output_dir,
            f"{base}_{name}_cleaned.csv"
        )
        print(f"[INFO] Saving to {out_file}")
        df_final.to_csv(out_file, index=False)

    print("[INFO] Preprocessing complete.")

if __name__ == '__main__':
    main()