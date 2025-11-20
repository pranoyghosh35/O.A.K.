import pandas as pd
from sklearn.pipeline import Pipeline

# Import all transformer submodules
import feature_engine.imputation as imputation
import feature_engine.encoding as encoding
import feature_engine.discretisation as discretisation
import feature_engine.outliers as outliers
import feature_engine.transformation as transformation
import feature_engine.creation as creation
import feature_engine.selection as selection
import feature_engine.datetime as datetime_f
import feature_engine.timeseries as timeseries
import feature_engine.preprocessing as preprocessing

import warnings

# Feature-Engine wrappers
from feature_engine.creation import MathFeatures, CombineWithReferenceFeature

# TSFresh imports
from tsfresh import extract_features, extract_relevant_features

GROUP_MODULES = {
    'imputation': imputation,
    'encoding': encoding,
    'discretisation': discretisation,
    'outlier': outliers,
    'transformation': transformation,
    'creation': creation,
    'selection': selection,
    'datetime': datetime_f,
    'timeseries': timeseries,
    'preprocessing': preprocessing,
}

def ft_engr_all(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Universal wrapper to apply ANY Feature-Engine transformer groups
    defined in `config`, in the order specified by config keys.
    """
    df_transformed = df.copy()
    steps = []
    for group, transforms in config.items():
        module = GROUP_MODULES.get(group)
        if module and isinstance(transforms, list):
            for t_cfg in transforms:
                cls = getattr(module, t_cfg['class'])
                transformer = cls(**t_cfg.get('params', {}))
                steps.append((f"{group}__{t_cfg['class']}", transformer))

    pipeline = Pipeline(steps)
    df_transformed = pipeline.fit_transform(df_transformed)
    return df_transformed

def ft_engr_auto(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """
    Auto-detect datetime columns and apply TSFresh feature extraction.
    If no datetime column, create an artificial time column.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    config : dict
        - column_id: str, unique ID column for TSFresh (optional)
        - target_var: str, target variable name for relevance filtering (optional)
        - n_jobs: int, TSFresh parallel jobs (default=0)
        - kind_to_fc_parameters: dict, TSFresh feature calculators config (optional)

    Returns
    -------
    pd.DataFrame
        DataFrame with original and extracted TSFresh features.
    """
    df_transformed = df.copy()
    # Identify datetime column
    datetime_cols = df_transformed.select_dtypes(include=['datetime64', 'datetime']).columns.tolist()

    if datetime_cols:
        time_col = datetime_cols[0]
    else:
        # create artificial time
        time_col = '_ft_time'
        now = pd.Timestamp.now()
        # increment time by row_index * 10 seconds
        df_transformed[time_col] = [now + pd.Timedelta(seconds=index * 10) for index in range(len(df_transformed))]
        warnings.warn(
            f"No datetime column found. Created artificial time column '{time_col}' incremented by row_number * 10 seconds. "
            "Features may be unphysical.", UserWarning
        )

    # Prepare TSFresh args
    ts_args = dict(
        column_id=config.get('column_id', None),
        column_sort=time_col,
        column_value=None,
        n_jobs=config.get('n_jobs', 0),
        kind_to_fc_parameters=config.get('kind_to_fc_parameters', None)
    )
    # If no column_id, use dummy series grouping
    if ts_args['column_id'] is None:
        df_tsf = df_transformed.copy()
        df_tsf['_ft_id'] = 0
        ts_args['column_id'] = '_ft_id'
    else:
        df_tsf = df_transformed

    # Extract features
    if 'target_var' in config:
        y = df_tsf[config['target_var']]
        X_features = extract_relevant_features(
            df_tsf,
            y,
            **ts_args
        )
    else:
        X_features = extract_features(
            df_tsf,
            **ts_args
        )

    # Drop helper cols
    for col in ['_ft_id', time_col]:
        if col in X_features.columns:
            X_features = X_features.drop(columns=[col])

    # Merge and return
    result = pd.concat([df.reset_index(drop=True), X_features.reset_index(drop=True)], axis=1)
    return result

if __name__ == "__main__":
    # Example usage for ft_engr_auto
    from sklearn.datasets import load_iris
    iris = load_iris()
    df_iris = pd.DataFrame(iris.data, columns=iris.feature_names)
    # No datetime, no target: extract all features
    config_auto = {'n_jobs': 1}
    df_out = ft_engr_auto(df_iris, config_auto)
    print(df_out.head())