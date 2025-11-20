"""
Module: util
-----------
Utility functions for resource profiling, model evaluation, and performance plotting.
"""
import time
import psutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    r2_score, mean_absolute_error, mean_squared_error,
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)

def evaluate_model(y_true, y_pred, task: str = 'regression', average: str = 'binary') -> dict:
    """
    Evaluates model predictions for regression or classification.

    Parameters
    ----------
    y_true : array-like
        True target values.
    y_pred : array-like
        Predicted values or labels.
    task : {'regression','classification'}, default 'regression'
        Type of task to evaluate.
    average : str, default 'binary'
        Averaging method for multi-class classification metrics.

    Returns
    -------
    metrics : dict
        Dictionary of evaluation metrics.
    """
    results = {}
    if task == 'regression':
        mse = mean_squared_error(y_true, y_pred)
        results['R2'] = r2_score(y_true, y_pred)
        results['MAE'] = mean_absolute_error(y_true, y_pred)
        results['RMSE'] = np.sqrt(mse)
    elif task == 'classification':
        results['Accuracy'] = accuracy_score(y_true, y_pred)
        results['Precision'] = precision_score(y_true, y_pred, average=average)
        results['Recall'] = recall_score(y_true, y_pred, average=average)
        results['F1'] = f1_score(y_true, y_pred, average=average)
        # try ROC AUC for binary
        try:
            results['ROC_AUC'] = roc_auc_score(y_true, y_pred)
        except Exception:
            pass
    else:
        raise ValueError("task must be 'regression' or 'classification'")
    return results


def track_resource_usage(func, *args, **kwargs):
    """
    Runs func(*args, **kwargs), returns its result plus resource usage:
    execution time, CPU percent, and memory usage (MB).

    Returns
    -------
    (result, time_sec, cpu_percent, mem_mb)
    """
    start = time.perf_counter()
    proc = psutil.Process()
    # Pre-call CPU and memory
    cpu_before = proc.cpu_percent(interval=None)
    mem_before = proc.memory_info().rss / 1024**2
    result = func(*args, **kwargs)
    # Post-call CPU and memory
    cpu_after = proc.cpu_percent(interval=None)
    mem_after = proc.memory_info().rss / 1024**2
    end = time.perf_counter()
    return (
        result,
        end - start,
        cpu_after - cpu_before,
        mem_after - mem_before
    )


def plot_bump_chart(results: dict):
    """
    Plots a bump chart of model performance metrics over different models.

    Parameters
    ----------
    results : dict
        Keys = model names, values = dict of metrics (e.g. {'R2':..., 'MAE':...}).
    """
    df = pd.DataFrame(results).T
    df = df.sort_values('R2', ascending=False)
    df[['R2','MAE','RMSE']].plot(
        kind='line',
        marker='o',
        figsize=(10, 6),
        title='Model Performance Comparison'
    )
    plt.xlabel('Model')
    plt.ylabel('Metric Value')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(title='Metrics')
    plt.tight_layout()
    plt.show()


def plot_waterfall_chart(resource_usage: list, hybrid_values: tuple):
    """
    Plots a waterfall chart comparing percentage differences in resource usage
    of models relative to a 'Hybrid' baseline.

    Parameters
    ----------
    resource_usage : list of lists
        Each element: [model_name, time_pct, cpu_pct, mem_pct]
    hybrid_values : tuple of floats
        Baseline absolute values (time_sec, cpu_pct, mem_mb).
    """
    df = pd.DataFrame(resource_usage, columns=['Model','Time%','CPU%','Memory%'])
    df.set_index('Model', inplace=True)
    categories = ['Time%','CPU%','Memory%']
    models = df.index.tolist()
    n = len(models)
    x = np.arange(len(categories))
    width = 0.8 / n

    fig, ax = plt.subplots(figsize=(10,6))
    for i, model in enumerate(models):
        ax.bar(
            x + i*width,
            df.loc[model, categories],
            width,
            label=model,
            alpha=0.7
        )
    ax.axhline(0, color='black', linestyle='--')
    ax.set_xticks(x + width*(n-1)/2)
    ax.set_xticklabels(categories)
    ax.set_ylabel('Percentage Difference (%)')
    ax.set_title('Resource Usage Difference vs Hybrid')
    ax.legend()
    # annotate hybrid
    for idx,val in enumerate(hybrid_values):
        ax.text(
            x[idx],
            ax.get_ylim()[0] - (ax.get_ylim()[1]-ax.get_ylim()[0])*0.05,
            f'{val:.2f}',
            ha='center', va='top', fontsize=9
        )
    plt.tight_layout()
    plt.show()
