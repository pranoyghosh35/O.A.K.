from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA

def remove_outliers_kde(series: pd.Series, alpha: float = 0.05, min_points: int = 150, show_kde: bool = False) -> pd.Series:
    if series.dropna().shape[0] < min_points:
        print(f"[INFO] KDE not calculated — not enough data points for alpha={alpha}. No outliers removed.")
        return series

    x = series.dropna().values
    kde = gaussian_kde(x)
    densities = kde(x)
    threshold = np.quantile(densities, alpha)

    filtered = series.copy()
    filtered.iloc[series.dropna().index[densities < threshold]] = np.nan  # Mark outliers as NaN

    if show_kde:
        import plotly.graph_objects as go
        xs = np.linspace(x.min(), x.max(), 1000)
        ys = kde(xs)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=xs, y=ys, mode='lines', name='KDE'))
        fig.add_vline(x=xs[np.argmax(ys)], line_dash="dash", line_color="green", name="Peak")
        fig.update_layout(title="KDE Plot with Density", xaxis_title=series.name, yaxis_title="Density")
        fig.show()

    return filtered

from sklearn.ensemble import IsolationForest

def remove_outliers_iforest(series: pd.Series, alpha: float = 0.05, random_state: int = 42) -> pd.Series:
    x = series.dropna().values.reshape(-1, 1)
    if x.shape[0] < 10:
        print("[INFO] Too few data points for Isolation Forest — skipping.")
        return series

    clf = IsolationForest(contamination=alpha, random_state=random_state)
    preds = clf.fit_predict(x)

    filtered = series.copy()
    filtered.iloc[series.dropna().index[preds == -1]] = np.nan  # Mark anomalies as NaN
    return filtered



def identify_index_col(df: pd.DataFrame, sort_col: str = None) -> pd.DataFrame:
    df_copy = df.copy()

    if sort_col:
        df_copy = df_copy.sort_values(by=sort_col, ascending=True)

    for col in df_copy.columns:
        if pd.api.types.is_datetime64_any_dtype(df_copy[col]):
            ts = df_copy[col].dropna()
            if ts.is_monotonic_increasing or ts.is_monotonic_decreasing:
                df_copy[col] = pd.to_datetime(df_copy[col])
                df_copy = df_copy.set_index(col)
                print(f"[INFO] Found time-series index column: '{col}'")
                return df_copy

        if pd.api.types.is_integer_dtype(df_copy[col]):
            idx = df_copy[col].dropna()
            if idx.min() >= 0 and idx.max() <= len(df_copy) and \
               (idx.is_monotonic_increasing or idx.is_monotonic_decreasing):
                df_copy = df_copy.set_index(col)
                print(f"[INFO] Found integer index column: '{col}'")
                return df_copy

    print("[INFO] No suitable index column found.")
    return df_copy


def remove_outliers(
    df: pd.DataFrame,
    methods: list = ['iforest', 'dbscan'],
    alpha: float = 0.05,
    min_points: int = 150,
    exclude: list = None,
    show_kde: bool = False,
    multi_dim: bool = False,
    random_state: int = 42
) -> pd.DataFrame:
    """
    Remove outliers from a DataFrame using various methods.
    
    Parameters:
    -----------
    df : pandas DataFrame
        Input DataFrame containing data to be cleaned
    methods : list
        List of methods to apply for outlier detection: 'iforest', 'dbscan', 'kde'
    alpha : float
        Significance level for outlier detection methods
    min_points : int
        Minimum number of points required for outlier detection
    exclude : list
        List of columns to exclude from outlier detection
    show_kde : bool
        Whether to visualize KDE plots for univariate outlier detection
    multi_dim : bool
        Whether to perform multi-dimensional outlier detection using PCA and 1D projection
    random_state : int
        Seed for random number generation
        
    Returns:
    --------
    pd.DataFrame
        Cleaned DataFrame with outliers replaced by NaN
    """
  
    df_clean = df.copy()
    exclude = exclude or []
    audit_log = {}
    
    # Filter only numeric columns
    numeric_cols = [col for col in df.columns 
                   if col not in exclude and pd.api.types.is_numeric_dtype(df[col])]
    
    if multi_dim and len(numeric_cols) > 1:
        print("\n[INFO] Performing multi-dimensional outlier detection")
        
        # 1. Min-max scaling
        scaler = MinMaxScaler()
        X = df_clean[numeric_cols].copy()
        
        # Handle missing values before scaling
        X = X.fillna(X.mean())
        X_scaled = scaler.fit_transform(X)
        
        # 2. PCA to 1D
        pca = PCA(n_components=1, random_state=random_state)
        X_pca = pca.fit_transform(X_scaled)
        
        # Create a Series from the PCA projection for using with helper functions
        pca_series = pd.Series(X_pca.flatten(), index=X.index)
        
        # 3. Apply outlier detection methods on the 1D projection
        outlier_mask = np.zeros(len(X_pca), dtype=bool)
        
        for method in methods:
            print(f" → Applying method: {method} on PCA projection")
            
            # Create a copy of the PCA series for this method
            method_series = pca_series.copy()
            
            if method == 'kde':
                # Use existing kde function on PCA series
                cleaned_series = remove_outliers_kde(
                    method_series, 
                    alpha=alpha, 
                    min_points=min_points, 
                    show_kde=show_kde
                )
                
            elif method == 'dbscan':
                # Use existing dbscan function on PCA series
                cleaned_series = remove_outliers_dbscan(method_series)
                
            elif method == 'iforest':
                # Use existing iforest function on PCA series
                cleaned_series = remove_outliers_iforest(
                    method_series, 
                    alpha=alpha, 
                    random_state=random_state
                )
                
            else:
                raise ValueError(f"[ERROR] Unknown method: {method}")
            
            # Update the outlier mask
            method_outlier_mask = cleaned_series.isna()
            outlier_mask = outlier_mask | method_outlier_mask.values
            
            print(f" [INFO] Identified {sum(method_outlier_mask)} outliers using {method}")
        
        # Visualize using LDA for the 1D projection
        print("\n[INFO] Visualizing outliers using LDA 1D projection")
        
        # Create a binary target variable (0 for normal, 1 for outlier)
        y = outlier_mask.astype(int)
        
        # Fit LDA using the original features and outlier labels
        lda = LDA(n_components=1)
        X_lda = lda.fit_transform(X_scaled, y)
        
        # Visualize the LDA projection
        plt.figure(figsize=(12, 6))
        plt.scatter(np.arange(len(X_lda))[~outlier_mask], X_lda[~outlier_mask], 
                   c='blue', s=30, alpha=0.5, label='Normal points')
        plt.scatter(np.arange(len(X_lda))[outlier_mask], X_lda[outlier_mask], 
                   c='red', s=50, alpha=0.7, label='Outliers')
        plt.title(f'LDA 1D Projection - {sum(outlier_mask)} outliers detected')
        plt.xlabel('Data point index')
        plt.ylabel('LDA 1D projection')
        
        # Display LDA equation
        feature_weights = lda.coef_[0]
        equation = "LDA = "
        for i, (col, weight) in enumerate(zip(numeric_cols, feature_weights)):
            sign = "+" if weight >= 0 else ""
            if i == 0:
                equation += f"{weight:.3f}*{col}"
            else:
                equation += f" {sign}{weight:.3f}*{col}"
        equation += f" {'+' if lda.intercept_[0] >= 0 else ''}{lda.intercept_[0]:.3f}"
        
        plt.figtext(0.5, 0.01, equation, ha='center', fontsize=12, 
                   bbox=dict(facecolor='white', alpha=0.8))
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()
        
        # Replace outliers with NaN for all numeric columns
        for col in numeric_cols:
            original_values = df_clean[col].values.copy()
            original_values[outlier_mask] = np.nan
            df_clean[col] = original_values
            
        # Log the total outliers removed
        for col in numeric_cols:
            audit_log[col] = {'multi_dim': sum(outlier_mask)}
    
    else:
        # Original column-by-column approach
        for col in df.columns:
            if col in exclude or not pd.api.types.is_numeric_dtype(df[col]):
                continue
                
            print(f"\n[INFO] Processing column: {col}")
            audit_log[col] = {}
            original_series = df_clean[col]
            current_series = original_series.copy()
            
            for method in methods:
                print(f" → Applying method: {method}")
                before_len = current_series.dropna().shape[0]
                
                if method == 'kde':
                    current_series = remove_outliers_kde(current_series, alpha=alpha, 
                                                        min_points=min_points, show_kde=show_kde)
                elif method == 'dbscan':
                    current_series = remove_outliers_dbscan(current_series)
                elif method == 'iforest':
                    current_series = remove_outliers_iforest(current_series, alpha=alpha, 
                                                           random_state=random_state)
                else:
                    raise ValueError(f"[ERROR] Unknown method: {method}")
                    
                after_len = current_series.dropna().shape[0]
                outliers_removed = before_len - after_len
                audit_log[col][method] = outliers_removed
                print(f" [INFO] Removed {outliers_removed} outliers using {method}")
                
            df_clean[col] = current_series
            
        # Visualization in case of multi_dim=False
        if show_kde:
            # Create a subplot for each column
            n_cols = len([c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])])
            if n_cols > 0:
                fig, axes = plt.subplots(n_cols, 1, figsize=(12, 4*n_cols))
                if n_cols == 1:
                    axes = [axes]  # Make it a list for consistent iteration
                
                i = 0
                for col in df.columns:
                    if col in exclude or not pd.api.types.is_numeric_dtype(df[col]):
                        continue
                    
                    # Plot original and cleaned distributions
                    sns.kdeplot(df[col].dropna(), ax=axes[i], label='Original')
                    sns.kdeplot(df_clean[col].dropna(), ax=axes[i], label='After outlier removal')
                    axes[i].set_title(f'Column: {col} - Before and After Outlier Removal')
                    axes[i].legend()
                    i += 1
                
                plt.tight_layout()
                plt.show()
    
    # Print summary
    print("\n=== Outlier Removal Summary ===")
    for col, methods_dict in audit_log.items():
        print(f"\n[Column: {col}]")
        for method, count in methods_dict.items():
            print(f" - {method}: {count} removed")
    
    return df_clean


# Note: Using existing helper functions as is
# remove_outliers_kde(series: pd.Series, alpha: float = 0.05, min_points: int = 150, show_kde: bool = False)
# remove_outliers_iforest(series: pd.Series, alpha: float = 0.05, random_state: int = 42)
# remove_outliers_dbscan(series: pd.Series)


# Example usage:
# df_clean = remove_outliers(
#     df=your_dataframe,
#     methods=['iforest', 'dbscan', 'kde'],
#     alpha=0.05,
#     min_points=150,
#     exclude=['categorical_column', 'id_column'],
#     show_kde=True,
#     multi_dim=True,  # Set to True for multi-dimensional outlier detection
#     random_state=42
# )


# Note: Using existing helper functions as is
# remove_outliers_kde(series: pd.Series, alpha: float = 0.05, min_points: int = 150, show_kde: bool = False)
# remove_outliers_iforest(series: pd.Series, alpha: float = 0.05, random_state: int = 42)
# remove_outliers_dbscan(series: pd.Series)


# Example usage:
# df_clean = remove_outliers(
#     df=your_dataframe,
#     methods=['iforest', 'dbscan', 'kde'],
#     alpha=0.05,
#     min_points=150,
#     exclude=['categorical_column', 'id_column'],
#     show_kde=True,
#     multi_dim=True,  # Set to True for multi-dimensional outlier detection
#     random_state=42
# )

from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from kneed import KneeLocator
import numpy as np
import pandas as pd

def remove_outliers_dbscan(series: pd.Series) -> pd.Series:
    # Prepare data
    x = series.dropna().values.reshape(-1, 1)
    n = x.shape[0]
    if n < 10:
        print("[INFO] Too few data points for DBSCAN — skipping.")
        return series

    # 1) Auto‐select min_samples
    D = x.shape[1]  # dimensionality == 1
    min_samples = max(5, D + 1)  # floor at 5 for stability :contentReference[oaicite:9]{index=9}

    # 2) Compute k‐distances
    neigh = NearestNeighbors(n_neighbors=min_samples)
    neigh.fit(x)
    dist, _ = neigh.kneighbors(x)
    k_distances = np.sort(dist[:, -1])

    # 3) Detect knee for eps
    kneedle = KneeLocator(
        np.arange(n), k_distances,
        curve='convex', direction='increasing'
    )
    eps = (k_distances[kneedle.knee]
           if kneedle.knee is not None
           else np.percentile(k_distances, 90)
          )  # fallback to 90th percentile :contentReference[oaicite:10]{index=10}

    # 4) Apply DBSCAN
    db = DBSCAN(eps=eps, min_samples=min_samples)
    labels = db.fit_predict(x)

    # 5) Filter out noise
    filtered = series.copy()
    # Mark noise (label == -1) as NaN
    filtered.iloc[series.dropna().index[labels == -1]] = np.nan

    return filtered
