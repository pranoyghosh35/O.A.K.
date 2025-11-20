"""
custom_automl.py
----------------
Module for an explainable AutoML pipeline with custom models, grid-search tuning,
resource profiling, and interactive Plotly dashboard. Includes SHAP, LIME,
performance evaluation, and model serialization.
"""

import os
import time
import joblib
import pandas as pd
import numpy as np
import shap
import lime.lime_tabular
from sklearn.model_selection import cross_val_predict, train_test_split, StratifiedKFold, KFold, GridSearchCV
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.base import clone
from util import evaluate_model, track_resource_usage, plot_bump_chart, plot_waterfall_chart
import plotly_dashboard


class CustomAutoML:
    """
    CustomAutoML for evaluation, optional grid-search tuning,
    explanations, profiling, model saving, and dashboard.

    Parameters
    ----------
    models : dict
        Name→sklearn-compatible estimator mapping.
    task : str
        'regression' or 'classification'.
    cv : int
        CV folds; if 1, uses train/test split.
    test_size : float
        Fraction for test split when cv=1.
    tune_params : dict
        Optional: name→param_grid dict for GridSearchCV.
    save_models : bool
        Save only tuned model if tuning, else save base. Default True.
    """
    def __init__(
        self,
        models: dict,
        task: str = 'regression',
        cv: int = 5,
        test_size: float = 0.2,
        tune_params: dict = None,
        save_models: bool = True
    ):
        self.task = task
        self.cv = cv
        self.test_size = test_size
        self.tune_params = tune_params or {}
        self.save_models = save_models
        self.models = models.copy()
        self.results = {}
        self.resource_stats = []
        self.predictions = {}

        # Baseline
        if task == 'regression':
            self.models['Baseline_Mean'] = DummyRegressor(strategy='mean')
        else:
            self.models['Baseline_MostFreq'] = DummyClassifier(strategy='most_frequent')

        # prepare save dir
        if self.save_models:
            self.save_dir = f"saved_output_{int(time.time())}"
            os.makedirs(self.save_dir, exist_ok=True)

    def _save(self, name: str, model, tuned: bool):
        """Save model if configured; only tuned if tuning enabled."""
        if not self.save_models:
            return
        if name in self.tune_params and not tuned:
            return
        suffix = '_tuned' if tuned else ''
        joblib.dump(model, os.path.join(self.save_dir, f"{name}{suffix}.joblib"))

    def fit(self, X: pd.DataFrame, y: pd.Series):
        """
        Fit each model, perform grid-search tuning if params provided,
        evaluate, explain, profile, and save.
        """
        for name, base in self.models.items():
            print(f"==> {name}")
            # clone base
            model = clone(base)
            tuned = False

            # grid search tuning
            if name in self.tune_params:
                grid = GridSearchCV(model, self.tune_params[name], cv=self.cv, n_jobs=-1)
                grid.fit(X, y)
                model = clone(grid.best_estimator_)
                tuned = True

            # predictions
            if self.cv > 1:
                cv = StratifiedKFold(self.cv) if self.task=='classification' else KFold(self.cv)
                y_pred = cross_val_predict(model, X, y, cv=cv)
                model.fit(X, y)
            else:
                X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=self.test_size, random_state=42)
                model.fit(X_tr, y_tr)
                y_pred = model.predict(X_te)

            # save
            self._save(name, model, tuned)

            # metrics
            self.results[name] = evaluate_model(y, y_pred, task=self.task)
            self.predictions[name] = y_pred

            # profiling
            _, t, cpu, mem = track_resource_usage(model.fit, X, y)
            self.resource_stats.append([name, t, cpu, mem])

            # SHAP
            try:
                expl = shap.Explainer(model, X)
                _ = expl(X)
            except:
                pass

            # LIME
            try:
                lime_exp = lime.lime_tabular.LimeTabularExplainer(
                    X.values, feature_names=X.columns.tolist(),
                    class_names=[str(c) for c in np.unique(y)], mode=self.task)
                _ = lime_exp.explain_instance(X.values[0], model.predict_proba if self.task=='classification' else model.predict)
            except:
                pass

    def generate_dashboard(self, output_path: str = None):
        """
        Build and launch interactive Plotly dashboard summarizing results.
        """
        base = self.resource_stats[0][1:]
        rel = [[n,*(100*(v-base[i])/base[i] for i,v in enumerate(vals[1:]))]
               for n,*vals in self.resource_stats]

        plot_bump_chart(self.results)
        plot_waterfall_chart(rel, tuple(base))
        plotly_dashboard.launch_dashboard(
            metrics=self.results,
            resource_usage=rel,
            predictions=self.predictions,
            output_path=output_path
        )


# Example
if __name__=='__main__':
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.datasets import load_diabetes

    data = load_diabetes()
    X, y = pd.DataFrame(data.data, columns=data.feature_names), pd.Series(data.target)

    models = {'RF': RandomForestRegressor()}
    tune_params = {'RF': {'n_estimators':[50,100], 'max_depth':[3,5]}}

    automl = CustomAutoML(models=models, task='regression', cv=5, test_size=0.2, tune_params=tune_params)
    automl.fit(X, y)
    automl.generate_dashboard()
