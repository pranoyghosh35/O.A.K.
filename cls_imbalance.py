import numpy as np
import pandas as pd
from pandas.api.types import is_string_dtype
from pandas import CategoricalDtype
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, recall_score
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import SMOTE, SMOTETomek, SMOTEENN, ADASYN
from sklearn.base import clone


def _check_target_distribution(df: pd.DataFrame, target_col: str):
    """
    Ensures target_col exists, is string or categorical, has >=2 classes,
    and the smallest class has at least 1/10th of the sum of the others.
    """
    if target_col not in df.columns:
        raise KeyError(f"Target column '{target_col}' not found.")

    dtype = df[target_col].dtype
    if not is_string_dtype(dtype) and not isinstance(dtype, CategoricalDtype):
        raise TypeError("Target column must be of string or categorical dtype.")

    freqs = df[target_col].value_counts()
    if freqs.size < 2:
        raise ValueError("Need at least two classes in target.")

    smallest = freqs.min()
    rest_sum = freqs.sum() - smallest
    if smallest < rest_sum / 10:
        raise ValueError(
            f"Smallest class '{freqs.idxmin()}' has {smallest} samples, "
            f"which is less than 1/10 of the rest ({rest_sum})."
        )
    return freqs


def _stratified_sample(df: pd.DataFrame, target_col: str, sample_frac: float = 0.3, random_state: int = 42):
    return train_test_split(
        df,
        train_size=sample_frac,
        stratify=df[target_col],
        random_state=random_state
    )[0]


def _binarize(df: pd.DataFrame, target_col: str):
    freqs = df[target_col].value_counts()
    minority = freqs.idxmin()
    df = df.copy()
    df['y_bin'] = np.where(df[target_col] == minority, 1, 0)
    return df, minority


def _find_best_ratio(df: pd.DataFrame, features: list, alpha: float = 0.05):
    ratios = {'5:1': 0.2, '4:1': 0.25, '3:1': 0.333, '2:1': 0.5}
    best, best_score = None, 0
    X = df[features]
    y = df['y_bin']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42
    )
    for name, frac in ratios.items():
        pipe = ImbPipeline([
            ('undersamp', RandomUnderSampler(sampling_strategy=frac, random_state=42)),
            ('smote', SMOTE(random_state=42)),
            ('clf', RandomForestClassifier(random_state=42))
        ])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        score = f1_score(y_test, preds)
        if score > best_score:
            best, best_score = name, score
    return best, ratios[best]


def _find_best_variant(df: pd.DataFrame, features: list, ratio_frac: float):
    variants = {
        'SMOTETomek': SMOTETomek(random_state=42),
        'SMOTEENN': SMOTEENN(random_state=42),
        'ADASYN': ADASYN(random_state=42)
    }
    best, best_score = None, 0
    X = df[features]
    y = df['y_bin']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42
    )
    for name, sampler in variants.items():
        pipe = ImbPipeline([
            ('undersamp', RandomUnderSampler(sampling_strategy=ratio_frac, random_state=42)),
            ('smote_var', clone(sampler)),
            ('clf', RandomForestClassifier(random_state=42))
        ])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        score = recall_score(y_test, preds)
        if score > best_score:
            best, best_score = name, score
    return best, variants[best]


def _resample_full(df: pd.DataFrame, features: list, ratio_frac: float, smote_sampler):
    pipe = ImbPipeline([
        ('undersamp', RandomUnderSampler(sampling_strategy=ratio_frac, random_state=42)),
        ('smote_var', smote_sampler)
    ])
    X_res, y_res = pipe.fit_resample(df[features], df['y_bin'])
    return X_res, y_res


def main_control(
    df: pd.DataFrame,
    target_col: str,
    features: list
) -> (pd.DataFrame, object):
    freqs = _check_target_distribution(df, target_col)
    df_work = df.copy()
    final_datasets = []

    for _ in range(len(freqs) - 1):
        df_sample = _stratified_sample(df_work, target_col)
        df_bin, minority = _binarize(df_sample, target_col)
        maj_count = (df_bin['y_bin'] == 0).sum()
        min_count = (df_bin['y_bin'] == 1).sum()
        ratio = maj_count / min_count
        if ratio > 5:
            best_ratio_name, best_ratio_frac = _find_best_ratio(df_bin, features)
        else:
            best_ratio_name, best_ratio_frac = None, ratio
        best_variant_name, best_variant = _find_best_variant(df_bin, features, best_ratio_frac)
        X_res, y_res = _resample_full(
            df_work.assign(y_bin=np.where(df_work[target_col] == minority, 1, 0)),
            features, best_ratio_frac, best_variant
        )
        final_datasets.append((X_res, y_res))
        df_work = df_work[df_work[target_col] != minority]
        freqs = df_work[target_col].value_counts()

    return final_datasets[-1]
