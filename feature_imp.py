"""
Module: feature_imp
------------------
Provides cross-validated feature importance analysis including:
1. Cross-fold correlation heatmaps (Pearson & Spearman).
2. Multicollinearity detection on averaged correlations.
3. Identification of strong input-output predictors across folds.
4. Cross-validated feature importance via RandomForest, XGBoost, and TabNet.
"""
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from pytorch_tabnet.tab_model import TabNetRegressor
import torch
import shap
from lime import lime_tabular

# Correlation threshold
STRONG_THRESHOLD = 0.8

def plot_cv_correlation_heatmaps(
    df: pd.DataFrame,
    input_cols: list,
    output_cols: list,
    sheet_num,
    cv: int = 5
):
    """
    Computes average Pearson and Spearman correlations across cv folds
    and plots heatmaps side by side.

    Parameters
    ----------
    df : pd.DataFrame
    input_cols : list of str
    output_cols : list of str
    sheet_num : int or str
    cv : int
        Number of cross-validation folds.
    """
    kf = KFold(n_splits=cv, shuffle=True, random_state=42)
    pear_mats = []
    spear_mats = []
    X = df[input_cols + output_cols]
    for train_idx, _ in kf.split(X):
        sub = X.iloc[train_idx]
        pear = sub.corr(method='pearson').loc[input_cols, output_cols]
        spear = sub.corr(method='spearman').loc[input_cols, output_cols]
        pear_mats.append(pear.values)
        spear_mats.append(spear.values)
    # average
    avg_pear = np.mean(pear_mats, axis=0)
    avg_spear = np.mean(spear_mats, axis=0)
    # DataFrames
    pear_df = pd.DataFrame(avg_pear, index=input_cols, columns=output_cols)
    spear_df = pd.DataFrame(avg_spear, index=input_cols, columns=output_cols)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    sns.heatmap(pear_df, annot=True, fmt='.2f', cmap='coolwarm', ax=axes[0])
    axes[0].set_title(f'Avg Pearson - Sheet {sheet_num}', fontsize=14)
    sns.heatmap(spear_df, annot=True, fmt='.2f', cmap='coolwarm', ax=axes[1])
    axes[1].set_title(f'Avg Spearman - Sheet {sheet_num}', fontsize=14)
    plt.tight_layout()
    plt.show()


def analyze_input_col_correlation(
    df: pd.DataFrame,
    input_cols: list,
    threshold: float = STRONG_THRESHOLD,
    cv: int = 5
):
    """
    Detects multicollinearity by averaging Pearson correlations across cv folds
    and removing redundant inputs above threshold.
    Returns correlated pairs and selected inputs.
    """
    kf = KFold(n_splits=cv, shuffle=True, random_state=42)
    corr_accum = np.zeros((len(input_cols), len(input_cols)))
    X = df[input_cols]
    for train_idx, _ in kf.split(X):
        sub = X.iloc[train_idx]
        corr_accum += sub.corr().values
    avg_corr = corr_accum / cv
    correlated_pairs = set()
    selected = set(input_cols)
    for i in range(len(input_cols)):
        for j in range(i+1, len(input_cols)):
            if abs(avg_corr[i,j]) > threshold:
                correlated_pairs.add((input_cols[i], input_cols[j]))
                selected.discard(input_cols[j])
    return correlated_pairs, list(selected)


def find_strong_predictors(
    df: pd.DataFrame,
    input_cols: list,
    output_cols: list,
    threshold: float = STRONG_THRESHOLD,
    cv: int = 5
):
    """
    Identifies inputs with avg Spearman corr >= threshold across cv folds.
    Returns dict mapping input to set of strong output cols.
    """
    kf = KFold(n_splits=cv, shuffle=True, random_state=42)
    corr_sum = {inp: {out:0 for out in output_cols} for inp in input_cols}
    for train_idx, _ in kf.split(df):
        sub = df.iloc[train_idx]
        corrs = sub[input_cols+output_cols].corr(method='spearman')
        for inp in input_cols:
            for out in output_cols:
                if abs(corrs.loc[inp,out]) >= threshold:
                    corr_sum[inp][out] += 1
    # require presence in at least half folds
    useful = {}
    for inp, outs in corr_sum.items():
        strong = {out for out,count in outs.items() if count >= cv/2}
        if strong:
            useful[inp] = strong
    return useful


def get_feature_importance_cv(
    X, y, input_cols,
    scale_factor: float = 1000,
    cv: int = 5
):
    """
    Computes mean feature importance via RF and XGB over cv folds,
    plots size-coded scatter, and returns importance DataFrame.
    """
    X_df = pd.DataFrame(X, columns=input_cols) if isinstance(X, np.ndarray) else X.copy()
    scaler = MinMaxScaler(); X_scaled = pd.DataFrame(scaler.fit_transform(X_df), columns=input_cols)
    rf_imp_accum = np.zeros(len(input_cols))
    xgb_imp_accum = np.zeros(len(input_cols))
    kf = KFold(n_splits=cv, shuffle=True, random_state=42)
    for train_idx, test_idx in kf.split(X_scaled):
        X_tr, y_tr = X_scaled.iloc[train_idx], y.iloc[train_idx]
        rf = RandomForestRegressor(n_estimators=100, random_state=42)
        xgb = XGBRegressor(n_estimators=100, random_state=42)
        rf.fit(X_tr, y_tr); xgb.fit(X_tr, y_tr)
        rf_imp_accum += rf.feature_importances_
        xgb_imp_accum += xgb.feature_importances_
    # average
    rf_imp = rf_imp_accum / cv
    xgb_imp = xgb_imp_accum / cv
    imp_df = pd.DataFrame({'Feature':input_cols, 'RF_MeanImp':rf_imp, 'XGB_MeanImp':xgb_imp})
    imp_df.sort_values('RF_MeanImp', ascending=False, inplace=True)
    # plot
    fig, axes = plt.subplots(1,2,figsize=(14,6))
    for ax,model in zip(axes,['RF_MeanImp','XGB_MeanImp']):
        vals = imp_df[model].values; names = imp_df['Feature'].values
        sizes = np.clip(vals*scale_factor,30,scale_factor)
        ax.vlines(range(len(names)),0,vals,color='gray',lw=2)
        ax.scatter(range(len(names)),vals,s=sizes,alpha=0.6,edgecolors='black')
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names,rotation=45,ha='right')
        ax.set_title(f'Feature Importance - {model}',fontsize=16)
        ax.grid(axis='y',linestyle='--',alpha=0.7)
    plt.tight_layout(); plt.show()
    return imp_df


def train_tabnet_cv(
    X, y, feature_names,
    cv: int = 5,
    max_epochs: int = 100,
    patience: int = 10
):
    """
    Trains TabNet across cv folds, reports avg metrics and overall feature importances.
    """
    r2s, maes, rmses = [],[],[]
    imp_accum = np.zeros(len(feature_names))
    kf = KFold(n_splits=cv, shuffle=True, random_state=42)
    for train_idx, test_idx in kf.split(X):
        X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
        X_te, y_te = X.iloc[test_idx], y.iloc[test_idx]
        model = TabNetRegressor(
            n_d=8,n_a=8,n_steps=3,gamma=1.3,lambda_sparse=1e-4,
            optimizer_fn=torch.optim.Adam,optimizer_params={'lr':0.02,'weight_decay':1e-5},
            mask_type='entmax',scheduler_params={'step_size':10,'gamma':0.9},scheduler_fn=torch.optim.lr_scheduler.StepLR,verbose=0
        )
        model.fit(
            X_tr.values,y_tr.values.reshape(-1,1),
            eval_set=[(X_te.values,y_te.values.reshape(-1,1))],
            eval_metric=['rmse'],max_epochs=max_epochs,patience=patience,
            batch_size=1024,virtual_batch_size=128,num_workers=0,drop_last=False
        )
        preds = model.predict(X_te.values).reshape(-1)
        r2s.append(r2_score(y_te,preds)); maes.append(mean_absolute_error(y_te,preds));
        rmses.append(mean_squared_error(y_te,preds,squared=False));
        imp_accum += model.feature_importances_
    # average
    metrics = {
        'R2': np.mean(r2s), 'MAE': np.mean(maes), 'RMSE': np.mean(rmses)
    }
    imp_df = pd.DataFrame({
        'Feature':feature_names,
        'TabNet_MeanImp':imp_accum/cv
    }).sort_values('TabNet_MeanImp',ascending=False)
    print(f"CV Metrics: R2={metrics['R2']:.3f}, MAE={metrics['MAE']:.3f}, RMSE={metrics['RMSE']:.3f}")
    return imp_df
