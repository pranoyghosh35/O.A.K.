"""
SavGolProphet - Advanced Time Series Forecasting with Savitzky-Golay Filtering
===============================================================================

A unified time series forecasting module that combines Savitzky-Golay filtering 
with Prophet-like components and Random Forest residual modeling.

🚀 KEY FEATURES:
================

📊 AUTO-DETECTION:
- Automatically detects time columns (datetime convertible)
- Auto-finds target columns (numeric with >5% coefficient of variation)
- Handles irregular timestamps and missing data
- Separates NaT (invalid datetime) from NaN (missing values)
- Cleans and sorts data automatically

🎛️ SAVITZKY-GOLAY FILTERING:
- Configurable window length and polynomial order
- Stores polynomial coefficients for precise interpolation
- Noise reduction with preservation of signal features
- Edge handling with padding

🔮 PROPHET-LIKE BASE MODEL:
- Linear trend component
- Daily seasonality (24-hour patterns)
- Weekly seasonality (7-day patterns)
- Detrended residual analysis
- Boundary correction for smooth continuity when RF disabled

🌳 RANDOM FOREST RESIDUAL MODELING:
- Models complex non-linear residual patterns
- Configurable depth, trees, and split criteria
- Rich feature engineering (time, lag, rolling stats)
- Feature importance analysis for residuals

📈 PERFORMANCE METRICS:
- MAE, RMSE in absolute and percentage terms
- R², MAPE, Bias analysis
- K-fold cross validation for honest generalization metrics
- Model comparison (Base vs RF vs Combined) with statistical significance
- Automatic improvement calculation with confidence intervals

🎯 RF-BASED UNCERTAINTY MODELING:
- Trains separate RF model to predict local variance at each timestamp
- Calculates robust local variance around SavGol fit (ignores outliers)
- Data-driven uncertainty prediction (not arbitrary growth functions)
- Automatic forecast stopping when uncertainty exceeds threshold
- Configurable outlier removal and variance window size

🔍 INTERPOLATION CAPABILITIES:
- SavGol coefficient-based interpolation within training period
- Missing data filling with multiple methods
- Irregular timestamp regularization
- Interpolation method comparison

📊 VISUALIZATION SUITE:
- Comprehensive multi-panel plots
- Feature importance charts
- Interpolation demonstrations
- Forecast vs actual comparisons

Author: AI Assistant
Version: 2.1
License: MIT
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from scipy import stats
import warnings
import os
warnings.filterwarnings('ignore')

try:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    RF_AVAILABLE = True
except ImportError:
    RF_AVAILABLE = False
    print("⚠️ Scikit-learn not available. Install with: pip install scikit-learn")


class SavGolProphet:
    """
    Unified Savitzky-Golay filter and Prophet-like forecasting with Random Forest residual modeling.
    
    This class provides a complete time series forecasting solution that combines:
    - Savitzky-Golay filtering for noise reduction
    - Prophet-like trend and seasonality modeling
    - Random Forest for complex residual pattern modeling
    - Advanced interpolation capabilities
    - Comprehensive performance analysis
    """
    
    def __init__(self, 
                 df=None,
                 time_col=None,
                 target_cols=None,
                 savgol_window_length: int = 25,
                 savgol_polyorder: int = 3,
                 use_forest_residual: bool = True,
                 rf_max_depth: int = 10,
                 rf_n_trees: int = 200,
                 rf_split_criteria: str = 'absolute_error',
                 random_state: int = 42,
                 show_performance_metrics: bool = True,
                 boundary_correction_method: str = 'fixed',
                 uncertainty_threshold_percent: float = 15.0,
                 uncertainty_window_size: int = 5,
                 uncertainty_outlier_threshold: float = 2.5):
        """
        Initialize SavGol Prophet.
        
        Args:
            df: Input dataframe (auto-detects columns if provided)
            time_col: Time column name (auto-detected if None)
            target_cols: Target column names (auto-detected if None)
            savgol_window_length: SavGol filter window size
            savgol_polyorder: SavGol polynomial order
            use_forest_residual: Enable Random Forest residual modeling
            rf_max_depth: Random Forest maximum depth
            rf_n_trees: Number of Random Forest trees
            rf_split_criteria: RF split criteria ('squared_error', 'absolute_error', etc.)
            random_state: Random seed for reproducibility
            show_performance_metrics: Display detailed performance metrics
            boundary_correction_method: Method for boundary correction when RF disabled
                'fixed' - Apply same correction to all future points (default)
                'decay' - Exponentially decay correction over time  
                'trend' - Apply correction following the trend
            uncertainty_threshold_percent: Stop forecasting when uncertainty exceeds this % of training data mean
            uncertainty_window_size: Window size for calculating local variance around each point
            uncertainty_outlier_threshold: IQR multiplier for removing outliers in uncertainty calculation
        """
        # Model parameters
        self.savgol_window_length = savgol_window_length if savgol_window_length % 2 == 1 else savgol_window_length + 1
        self.savgol_polyorder = min(savgol_polyorder, self.savgol_window_length - 1)
        self.use_forest_residual = use_forest_residual and RF_AVAILABLE
        self.show_performance_metrics = show_performance_metrics
        self.boundary_correction_method = boundary_correction_method
        
        # Uncertainty parameters
        self.uncertainty_threshold_percent = uncertainty_threshold_percent
        self.uncertainty_window_size = uncertainty_window_size
        self.uncertainty_outlier_threshold = uncertainty_outlier_threshold
        
        # Random Forest parameters
        self.rf_max_depth = rf_max_depth
        self.rf_n_trees = rf_n_trees
        self.rf_split_criteria = rf_split_criteria
        self.random_state = random_state
        
        # Data storage
        self.df = None
        self.time_col = None
        self.target_cols = None
        self.models = {}  # Store one model per target column
        
        # Set data if provided
        if df is not None:
            self.set_data(df, time_col, target_cols)
        
        if not RF_AVAILABLE and use_forest_residual:
            print("⚠️ Scikit-learn not available, falling back to base model only")
            self.use_forest_residual = False
    
    # ============================================================================
    # DATA SETUP AND AUTO-DETECTION
    # ============================================================================
    
    def set_data(self, df, time_col=None, target_cols=None):
        """Set the data for the model with auto-detection capabilities."""
        print("📊 Setting up data...")
        
        if df is None or df.empty:
            raise ValueError("DataFrame cannot be None or empty")
        
        # Auto-detect time column if not provided
        if time_col is None:
            self.time_col = self._auto_detect_time_column(df)
        else:
            if time_col not in df.columns:
                raise ValueError(f"Time column '{time_col}' not found in DataFrame")
            self.time_col = time_col
        
        # Clean data
        self.df = self._clean_data(df, self.time_col)
        
        # Auto-detect target columns if not provided
        if target_cols is None:
            self.target_cols = self._auto_detect_target_columns(self.df, self.time_col)
        else:
            missing_cols = [col for col in target_cols if col not in self.df.columns]
            if missing_cols:
                raise ValueError(f"Target columns not found: {missing_cols}")
            self.target_cols = target_cols
        
        print(f"   ✅ Setup complete: {len(self.target_cols)} target(s), {len(self.df)} samples")
        return self
    
    def _auto_detect_time_column(self, df):
        """Auto-detect time column by trying to convert to datetime."""
        print("🔍 Auto-detecting time column...")
        
        for col in df.columns:
            try:
                pd.to_datetime(df[col], errors='raise')
                print(f"   ✅ Found time column: '{col}'")
                return col
            except:
                continue
        
        raise ValueError("❌ No valid time column found. Please specify time_col parameter.")
    
    def _auto_detect_target_columns(self, df, exclude_time_col):
        """Auto-detect target columns (numeric columns with >5% variance relative to mean)."""
        print("🔍 Auto-detecting target columns...")
        
        target_cols = []
        
        for col in df.columns:
            if col == exclude_time_col:
                continue
                
            # Check if numeric
            if pd.api.types.is_numeric_dtype(df[col]):
                # Skip if all NaN
                if df[col].isnull().all():
                    print(f"   ⚠️ Skipping '{col}': all NaN values")
                    continue
                
                # Calculate variance relative to mean (coefficient of variation)
                col_mean = df[col].mean()
                col_std = df[col].std()
                
                if col_mean != 0:
                    cv = (col_std / abs(col_mean)) * 100  # Coefficient of variation in %
                    if cv > 5.0:  # >5% variance relative to mean
                        target_cols.append(col)
                        print(f"   ✅ Found target column: '{col}' (CV: {cv:.2f}%, std: {col_std:.3f})")
                    else:
                        print(f"   ⚠️ Skipping '{col}': low variance relative to mean (CV: {cv:.2f}%)")
                else:
                    # If mean is 0, use absolute variance
                    if col_std > 0.01:  # Minimum absolute standard deviation
                        target_cols.append(col)
                        print(f"   ✅ Found target column: '{col}' (zero mean, std: {col_std:.3f})")
                    else:
                        print(f"   ⚠️ Skipping '{col}': near-constant values (std: {col_std:.6f})")
            else:
                print(f"   ⚠️ Skipping '{col}': not numeric")
        
        if not target_cols:
            raise ValueError("❌ No valid target columns found. Please specify target_cols parameter.")
        
        return target_cols
    
    def _clean_data(self, df, time_col):
        """Clean data by removing rows with NaT (invalid datetime) but preserving NaN in target columns."""
        print("🧹 Cleaning data...")
        
        original_len = len(df)
        df_clean = df.copy()
        
        # Convert time column to datetime, invalid dates become NaT
        df_clean[time_col] = pd.to_datetime(df_clean[time_col], errors='coerce')
        
        # Remove rows with NaT (Not a Time) in time column
        nat_mask = df_clean[time_col].isna()
        nat_count = nat_mask.sum()
        
        if nat_count > 0:
            print(f"   ⚠️ Removing {nat_count} rows with invalid datetime values (NaT)")
            df_clean = df_clean.dropna(subset=[time_col])
        
        # Sort by time
        df_clean = df_clean.sort_values(time_col).reset_index(drop=True)
        
        cleaned_len = len(df_clean)
        removed = original_len - cleaned_len
        
        # Check for NaN values in target columns (these will be handled during interpolation)
        nan_info = {}
        for col in df_clean.columns:
            if col != time_col and pd.api.types.is_numeric_dtype(df_clean[col]):
                nan_count = df_clean[col].isnull().sum()
                if nan_count > 0:
                    nan_info[col] = nan_count
        
        print(f"   📊 Data cleaning: {original_len} → {cleaned_len} rows ({removed} NaT removed)")
        print(f"   📅 Time range: {df_clean[time_col].min()} to {df_clean[time_col].max()}")
        
        if nan_info:
            print(f"   📋 NaN values preserved for interpolation:")
            for col, count in nan_info.items():
                percent = (count / cleaned_len) * 100
                print(f"      {col}: {count} NaN values ({percent:.1f}%)")
        
        return df_clean
    
    # ============================================================================
    # SAVITZKY-GOLAY FILTERING AND PREPROCESSING
    # ============================================================================
    
    def _ensure_numpy_array(self, data):
        """Ensure data is numpy array."""
        if isinstance(data, (pd.Series, pd.Index)):
            return data.values
        elif hasattr(data, 'to_numpy'):
            return data.to_numpy()
        elif not isinstance(data, np.ndarray):
            return np.array(data)
        return data
    
    def _apply_savitzky_golay_filter(self, values, target_name):
        """Apply Savitzky-Golay filter to smooth data, handling NaN values."""
        values = self._ensure_numpy_array(values)
        
        # Find NaN mask
        valid_mask = ~np.isnan(values)
        nan_count = (~valid_mask).sum()
        
        if not np.any(valid_mask):
            print(f"   ⚠️ Warning: All values are NaN for {target_name}")
            return values, valid_mask
        
        if nan_count > 0:
            print(f"   📊 Found {nan_count} NaN values in {target_name} ({nan_count/len(values)*100:.1f}%)")
        
        valid_values = values[valid_mask]
        
        if len(valid_values) < self.savgol_window_length:
            window_length = len(valid_values) if len(valid_values) % 2 == 1 else len(valid_values) - 1
            if window_length < 3:
                print(f"   ⚠️ Not enough data for SavGol filter: {target_name}")
                return values, valid_mask
            polyorder = min(self.savgol_polyorder, window_length - 1)
        else:
            window_length = self.savgol_window_length
            polyorder = self.savgol_polyorder
        
        try:
            filtered_valid = savgol_filter(valid_values, window_length, polyorder, mode='nearest')
            
            # Create full filtered array maintaining original structure
            filtered_values = np.full_like(values, np.nan, dtype=float)
            filtered_values[valid_mask] = filtered_valid
            
            noise_reduction = np.std(valid_values - filtered_valid)
            print(f"   🎛️ SavGol Filter [{target_name}]: window={window_length}, poly={polyorder}")
            print(f"   📊 Valid points: {len(valid_values)}/{len(values)}, Noise reduction: {noise_reduction:.4f}")
            
            return filtered_values, valid_mask
            
        except Exception as e:
            print(f"   ⚠️ SavGol failed for {target_name}: {e}")
            return values, valid_mask
    
    def _store_savgol_coefficients(self, values, target_col):
        """Store SavGol polynomial coefficients for interpolation."""
        print(f"   💾 Storing SavGol coefficients for interpolation: {target_col}")
        
        wl = self.savgol_window_length
        po = self.savgol_polyorder
        half = (wl - 1) // 2
        
        padded = np.pad(values, (half, half), mode='edge')
        coeffs = []
        xvals = np.arange(-half, half + 1)
        
        for i in range(len(values)):
            window = padded[i : i + wl]
            poly_coeffs = np.polyfit(xvals, window, po)
            coeffs.append(poly_coeffs)
        
        print(f"      ✅ Stored {len(coeffs)} polynomial coefficients (degree {po})")
        return coeffs, half
    
    def _detect_time_frequency(self, dates):
        """Detect time frequency from dates."""
        if len(dates) < 2:
            return pd.Timedelta('1H')
        
        time_diffs = dates.diff().dropna()
        if len(time_diffs) == 0:
            return pd.Timedelta('1H')
        
        if time_diffs.nunique() == 1:
            freq = time_diffs.iloc[0]
            print(f"      📅 Regular time frequency detected: {freq}")
            return freq
        
        median_diff = time_diffs.median()
        print(f"      📅 Irregular timestamps detected, using median freq: {median_diff}")
        return median_diff
    
    # ============================================================================
    # FEATURE ENGINEERING
    # ============================================================================
    
    def _create_time_features(self, dates):
        """Create time-based features for Random Forest."""
        dates = pd.DatetimeIndex(dates)
        
        features = pd.DataFrame(index=dates)
        
        # Basic time features
        features['hour'] = dates.hour
        features['day_of_week'] = dates.dayofweek
        features['day_of_month'] = dates.day
        features['month'] = dates.month
        features['quarter'] = dates.quarter
        features['day_of_year'] = dates.dayofyear
        features['week_of_year'] = dates.isocalendar().week
        
        # Cyclical encoding
        features['hour_sin'] = np.sin(2 * np.pi * features['hour'] / 24)
        features['hour_cos'] = np.cos(2 * np.pi * features['hour'] / 24)
        features['dow_sin'] = np.sin(2 * np.pi * features['day_of_week'] / 7)
        features['dow_cos'] = np.cos(2 * np.pi * features['day_of_week'] / 7)
        features['month_sin'] = np.sin(2 * np.pi * features['month'] / 12)
        features['month_cos'] = np.cos(2 * np.pi * features['month'] / 12)
        
        # Time since start
        start_date = dates[0]
        features['days_since_start'] = (dates - start_date).days
        features['hours_since_start'] = (dates - start_date).total_seconds() / 3600
        features['is_weekend'] = (features['day_of_week'] >= 5).astype(int)
        
        return features
    
    def _create_lag_features(self, values, lags=[1, 2, 3, 6, 12, 24, 48, 168]):
        """Create lag features from residuals with proper indexing."""
        features = pd.DataFrame(index=range(len(values)))
        
        for lag in lags:
            if lag < len(values):
                lag_values = np.full(len(values), np.nan)  # Initialize with NaN
                lag_values[lag:] = values[:-lag]  # Shift values by lag
                features[f'lag_{lag}'] = lag_values
        
        return features
    
    def _create_rolling_features(self, values, windows=[6, 12, 24, 48, 168]):
        """Create rolling statistical features with proper indexing."""
        features = pd.DataFrame(index=range(len(values)))
        series = pd.Series(values)
        
        for window in windows:
            if window <= len(values):
                features[f'rolling_mean_{window}'] = series.rolling(window, min_periods=1).mean()
                features[f'rolling_std_{window}'] = series.rolling(window, min_periods=1).std()
                features[f'rolling_max_{window}'] = series.rolling(window, min_periods=1).max()
                features[f'rolling_min_{window}'] = series.rolling(window, min_periods=1).min()
        
        return features
    
    def _combine_features(self, time_features, lag_features, rolling_features):
        """Combine all feature types into a single DataFrame."""
        # Reset indices to ensure proper concatenation
        time_features.reset_index(drop=True, inplace=True)
        lag_features.reset_index(drop=True, inplace=True)
        rolling_features.reset_index(drop=True, inplace=True)
        
        # Concatenate features
        all_features = pd.concat([time_features, lag_features, rolling_features], axis=1)
        all_features = all_features.fillna(method='bfill').fillna(method='ffill').fillna(0)
        
        return all_features
    
    # ============================================================================
    # BASE MODEL (TREND + SEASONALITY)
    # ============================================================================
    
    def _fit_base_model(self, dates, filtered_values):
        """Fit base Prophet-like model with trend and seasonality."""
        # Fit linear trend
        x = np.arange(len(filtered_values))
        trend_slope, trend_intercept = np.polyfit(x, filtered_values, 1)
        
        # Detrend for seasonality extraction
        detrended = filtered_values - (trend_intercept + trend_slope * x)
        
        # Daily seasonality (24-hour patterns)
        daily_pattern = np.zeros(24)
        for h in range(24):
            mask = dates.dt.hour == h
            if mask.any():
                daily_pattern[h] = detrended[mask].mean()
        
        # Weekly seasonality (7-day patterns)
        weekly_pattern = np.zeros(7)
        for d in range(7):
            mask = dates.dt.weekday == d
            if mask.any():
                weekly_pattern[d] = detrended[mask].mean()
        
        return {
            'trend_slope': trend_slope,
            'trend_intercept': trend_intercept,
            'daily_pattern': daily_pattern,
            'weekly_pattern': weekly_pattern
        }
    
    def _calculate_base_predictions(self, dates, trend_intercept, trend_slope, daily_pattern, weekly_pattern):
        """Calculate base model predictions for given dates."""
        x = np.arange(len(dates))
        trend = trend_intercept + trend_slope * x
        daily = np.array([daily_pattern[hour % 24] for hour in dates.dt.hour])
        weekly = np.array([weekly_pattern[day % 7] for day in dates.dt.weekday])
        return trend + daily + weekly
    
    def base_model_prediction(self, target_col, dates=None):
        """Generate predictions from the base Prophet-like model only."""
        if target_col not in self.models:
            raise ValueError(f"Model for '{target_col}' not fitted. Call fit() first.")
        
        model_data = self.models[target_col]
        
        if dates is None:
            dates = model_data['valid_dates']
        
        dates = pd.DatetimeIndex(dates)
        
        is_training = all(d in model_data['valid_dates'] for d in dates)
        
        if is_training:
            time_idx = np.array([np.where(model_data['valid_dates'] == d)[0][0] 
                               for d in dates if d in model_data['valid_dates']])
            if len(time_idx) != len(dates):
                time_idx = np.arange(len(dates))
        else:
            valid_train_length = len(model_data['valid_dates'])
            time_idx = np.arange(valid_train_length, valid_train_length + len(dates))
        
        trend = model_data['trend_intercept'] + model_data['trend_slope'] * time_idx
        daily = np.array([model_data['daily_pattern'][hour % 24] for hour in dates.hour])
        weekly = np.array([model_data['weekly_pattern'][day % 7] for day in dates.weekday])
        
        return trend + daily + weekly
    
    # ============================================================================
    # RANDOM FOREST RESIDUAL MODELING
    # ============================================================================
    
    def _fit_forest_residual_model(self, model_data, target_col):
        """Fit Random Forest model on residuals."""
        print(f"   🌳 Training Random Forest residual model for '{target_col}'...")
        
        residuals = model_data['residuals']
        dates = model_data['valid_dates']
        
        print(f"      Residual statistics: mean={np.mean(residuals):.4f}, std={np.std(residuals):.4f}")
        
        # Create features
        time_features = self._create_time_features(dates)
        lag_features = self._create_lag_features(residuals)
        rolling_features = self._create_rolling_features(residuals)
        
        # Combine features
        all_features = self._combine_features(time_features, lag_features, rolling_features)
        
        # Ensure consistent sample sizes
        min_len = min(len(all_features), len(residuals))
        X_train = all_features.iloc[:min_len].values
        y_train = residuals[:min_len]
        
        print(f"      📊 Training data: X_train={X_train.shape}, y_train={len(y_train)}")
        
        # Train Random Forest
        forest_model = RandomForestRegressor(
            n_estimators=self.rf_n_trees,
            max_depth=self.rf_max_depth,
            criterion=self.rf_split_criteria,
            random_state=self.random_state,
            n_jobs=-1
        )
        
        forest_model.fit(X_train, y_train)
        
        # Calculate feature importance
        feature_importance = pd.DataFrame({
            'feature': all_features.columns.tolist(),
            'importance': forest_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        # Calculate training performance
        residual_predictions = forest_model.predict(X_train)
        rf_metrics = self._calculate_performance_metrics(
            y_train, residual_predictions, 'RF Residual (Train)', target_col
        )
        
        print(f"      ✅ Random Forest trained:")
        print(f"         RMSE: {rf_metrics['rmse']:.4f} ({rf_metrics['rmse_percent']:.2f}%)")
        print(f"         R²:   {rf_metrics['r2']:.4f}")
        print(f"      🎯 Top 3 features: {', '.join(feature_importance.head(3)['feature'].tolist())}")
        
        # Store results
        model_data['forest_model'] = forest_model
        model_data['feature_names'] = all_features.columns.tolist()
        model_data['feature_importance'] = feature_importance
        model_data['rf_metrics'] = rf_metrics
    
    def forest_residue_prediction(self, target_col, dates):
        """Generate predictions from the Random Forest residual model."""
        if not self.use_forest_residual:
            return np.zeros(len(dates))
        
        if target_col not in self.models:
            raise ValueError(f"Model for '{target_col}' not fitted. Call fit() first.")
        
        model_data = self.models[target_col]
        
        if 'forest_model' not in model_data:
            return np.zeros(len(dates))
        
        dates = pd.DatetimeIndex(dates)
        
        # Create features for future dates
        time_features = self._create_time_features(dates)
        
        # For lag and rolling features, use zeros for future predictions
        extended_residuals = np.zeros(len(dates))
        lag_features = self._create_lag_features(extended_residuals)
        rolling_features = self._create_rolling_features(extended_residuals)
        
        # Combine features
        all_features = self._combine_features(time_features, lag_features, rolling_features)
        
        # Ensure we have the same features as training
        for feature in model_data['feature_names']:
            if feature not in all_features.columns:
                all_features[feature] = 0
        
        # Reorder columns to match training
        all_features = all_features[model_data['feature_names']]
        X_future = all_features.values
        residual_predictions = model_data['forest_model'].predict(X_future)
        
        return residual_predictions
    
    # ============================================================================
    # PERFORMANCE METRICS AND EVALUATION
    # ============================================================================
    
    def _calculate_performance_metrics(self, actual, predicted, model_name, target_col):
        """Calculate comprehensive performance metrics."""
        mask = ~(np.isnan(actual) | np.isnan(predicted))
        actual_clean = actual[mask]
        predicted_clean = predicted[mask]
        
        if len(actual_clean) == 0:
            return None
        
        mae = mean_absolute_error(actual_clean, predicted_clean)
        rmse = np.sqrt(mean_squared_error(actual_clean, predicted_clean))
        r2 = r2_score(actual_clean, predicted_clean)
        
        mean_actual = np.mean(np.abs(actual_clean))
        mae_percent = (mae / mean_actual) * 100 if mean_actual != 0 else 0
        rmse_percent = (rmse / mean_actual) * 100 if mean_actual != 0 else 0
        mape = np.mean(np.abs((actual_clean - predicted_clean) / np.abs(actual_clean))) * 100
        
        bias = np.mean(predicted_clean - actual_clean)
        bias_percent = (bias / mean_actual) * 100 if mean_actual != 0 else 0
        
        return {
            'model': model_name,
            'target': target_col,
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'mae_percent': mae_percent,
            'rmse_percent': rmse_percent,
            'mape': mape,
            'bias': bias,
            'bias_percent': bias_percent,
            'n_points': len(actual_clean)
        }
    
    def _display_performance_metrics(self, metrics_list, target_col):
        """Display performance metrics in a formatted table."""
        if not metrics_list or len(metrics_list) == 0:
            print(f"   ❌ No performance metrics available for {target_col}")
            return
        
        print(f"\n📊 Performance Metrics for {target_col}")
        print("=" * 80)
        
        header = f"{'Model':<15} {'MAE':<10} {'RMSE':<10} {'MAE%':<10} {'RMSE%':<10} {'MAPE%':<10} {'R²':<10} {'Bias%':<10}"
        print(header)
        print("-" * 80)
        
        for metrics in metrics_list:
            if metrics is None:
                continue
                
            row = (f"{metrics['model']:<15} "
                   f"{metrics['mae']:<10.4f} "
                   f"{metrics['rmse']:<10.4f} "
                   f"{metrics['mae_percent']:<10.2f} "
                   f"{metrics['rmse_percent']:<10.2f} "
                   f"{metrics['mape']:<10.2f} "
                   f"{metrics['r2']:<10.4f} "
                   f"{metrics['bias_percent']:<10.2f}")
            print(row)
        
        print("-" * 80)
        
        # Performance comparison
        if len(metrics_list) > 1:
            base_metrics = next((m for m in metrics_list if 'base' in m['model'].lower()), None)
            combined_metrics = next((m for m in metrics_list if 'combined' in m['model'].lower()), None)
            
            if base_metrics and combined_metrics:
                mae_improvement = ((base_metrics['mae'] - combined_metrics['mae']) / base_metrics['mae']) * 100
                rmse_improvement = ((base_metrics['rmse'] - combined_metrics['rmse']) / base_metrics['rmse']) * 100
                r2_improvement = combined_metrics['r2'] - base_metrics['r2']
                
                print(f"🎯 Model Improvement Summary:")
                print(f"   MAE improvement: {mae_improvement:+.2f}%")
                print(f"   RMSE improvement: {rmse_improvement:+.2f}%")
                print(f"   R² improvement: {r2_improvement:+.4f}")
                
                if mae_improvement > 0 and rmse_improvement > 0:
                    print(f"   ✅ Combined model outperforms base model")
                else:
                    print(f"   ⚠️ Combined model performance mixed - check for overfitting")
    
    # ============================================================================
    # CROSS-VALIDATION
    # ============================================================================
    
    def eval(self, target_cols=None, k_folds=5, show_details=True):
        """
        Evaluate model performance using k-fold cross validation for honest metrics.
        Uses the same hyperparameters as defined in constructor but trains on k-1 folds, tests on 1.
        """
        if self.df is None:
            raise ValueError("No data set. Call set_data() first or provide df in constructor.")
        
        if target_cols is None:
            target_cols = self.target_cols
        elif isinstance(target_cols, str):
            target_cols = [target_cols]
        
        print(f"📊 Evaluating with {k_folds}-fold cross validation for {len(target_cols)} target(s)...")
        print(f"🎛️ Using hyperparameters: window={self.savgol_window_length}, RF={self.use_forest_residual}")
        
        cv_results = {}
        
        for target_col in target_cols:
            print(f"\n🔍 Cross-validating target: '{target_col}'")
            
            # Get clean data for this target
            dates = self.df[self.time_col]
            values = self.df[target_col].values
            
            filtered_values, valid_mask = self._apply_savitzky_golay_filter(values, target_col)
            
            valid_dates = dates[valid_mask]
            valid_raw_values = values[valid_mask]
            valid_filtered_values = filtered_values[valid_mask]
            
            if len(valid_filtered_values) < k_folds * 10:
                print(f"   ⚠️ Insufficient data for {k_folds}-fold CV: {target_col}, skipping...")
                continue
            
            # Perform cross-validation
            fold_results = self._perform_cv_folds(
                valid_dates, valid_raw_values, valid_filtered_values, 
                target_col, k_folds, show_details
            )
            
            if len(fold_results) < 2:
                print(f"   ❌ Insufficient successful folds for {target_col}")
                continue
            
            # Aggregate results across folds
            cv_metrics = self._aggregate_cv_results(fold_results, target_col)
            cv_results[target_col] = cv_metrics
            
            # Display results
            self._display_cv_results(cv_metrics, target_col)
        
        print(f"\n🎉 Cross-validation complete!")
        return cv_results
    
    def _perform_cv_folds(self, valid_dates, valid_raw_values, valid_filtered_values, 
                         target_col, k_folds, show_details):
        """Perform k-fold cross-validation."""
        fold_size = len(valid_filtered_values) // k_folds
        fold_results = []
        
        print(f"   📊 Data: {len(valid_filtered_values)} points, ~{fold_size} per fold")
        
        for fold in range(k_folds):
            if show_details:
                print(f"   🔄 Fold {fold + 1}/{k_folds}...")
            
            # Time-series aware split: test on sequential chunk, train on rest
            test_start = fold * fold_size
            test_end = test_start + fold_size if fold < k_folds - 1 else len(valid_filtered_values)
            
            # Create train/test splits
            train_indices = list(range(0, test_start)) + list(range(test_end, len(valid_filtered_values)))
            test_indices = list(range(test_start, test_end))
            
            if len(train_indices) < 20 or len(test_indices) < 5:
                print(f"      ⚠️ Skipping fold {fold + 1}: insufficient data")
                continue
            
            # Split data
            train_dates = valid_dates.iloc[train_indices]
            train_raw = valid_raw_values[train_indices]
            train_filtered = valid_filtered_values[train_indices]
            
            test_dates = valid_dates.iloc[test_indices]
            test_filtered = valid_filtered_values[test_indices]
            
            try:
                # Fit model on training fold
                fold_model_data = self._fit_fold_model(
                    train_dates, train_raw, train_filtered, target_col
                )
                
                # Predict on test fold
                fold_metrics = self._evaluate_fold(
                    fold_model_data, test_dates, test_filtered, target_col
                )
                
                fold_results.append(fold_metrics)
                
                if show_details:
                    print(f"      Base RMSE: {fold_metrics['base_rmse_percent']:.2f}%")
                    if 'combined_rmse_percent' in fold_metrics:
                        print(f"      Combined RMSE: {fold_metrics['combined_rmse_percent']:.2f}%")
            
            except Exception as e:
                print(f"      ❌ Fold {fold + 1} failed: {e}")
                continue
        
        return fold_results
    
    def _fit_fold_model(self, train_dates, train_raw, train_filtered, target_col):
        """Fit model on a single fold's training data."""
        # Fit base model components
        base_components = self._fit_base_model(train_dates, train_filtered)
        
        # Calculate base predictions and residuals
        base_predictions = self._calculate_base_predictions(
            train_dates, 
            base_components['trend_intercept'], 
            base_components['trend_slope'],
            base_components['daily_pattern'], 
            base_components['weekly_pattern']
        )
        residuals = train_filtered - base_predictions
        
        # Calculate boundary correction
        boundary_correction = 0.0
        if not self.use_forest_residual:
            boundary_correction = train_filtered[-1] - base_predictions[-1]
        
        fold_model_data = {
            'train_dates': train_dates,
            'residuals': residuals,
            'boundary_correction': boundary_correction,
            **base_components
        }
        
        # Fit Random Forest if enabled
        if self.use_forest_residual and len(residuals) >= 10:
            self._fit_fold_forest_model(fold_model_data, residuals, train_dates)
        
        return fold_model_data
    
    def _fit_fold_forest_model(self, fold_model_data, residuals, train_dates):
        """Fit Random Forest on fold's training residuals."""
        # Create features
        time_features = self._create_time_features(train_dates)
        lag_features = self._create_lag_features(residuals)
        rolling_features = self._create_rolling_features(residuals)
        
        # Combine features
        all_features = self._combine_features(time_features, lag_features, rolling_features)
        
        # Ensure consistent sizes
        min_len = min(len(all_features), len(residuals))
        X_train = all_features.iloc[:min_len].values
        y_train = residuals[:min_len]
        
        if len(X_train) < 10:  # Need minimum samples for RF
            return
        
        # Train Random Forest
        forest_model = RandomForestRegressor(
            n_estimators=self.rf_n_trees,
            max_depth=self.rf_max_depth,
            criterion=self.rf_split_criteria,
            random_state=self.random_state,
            n_jobs=-1
        )
        
        forest_model.fit(X_train, y_train)
        
        fold_model_data['forest_model'] = forest_model
        fold_model_data['feature_names'] = all_features.columns.tolist()
    
    def _evaluate_fold(self, fold_model_data, test_dates, test_filtered, target_col):
        """Evaluate model on a single fold's test data."""
        # Get base model predictions on test data
        train_length = len(fold_model_data['train_dates'])
        test_time_idx = np.arange(train_length, train_length + len(test_dates))
        
        trend = (fold_model_data['trend_intercept'] + 
                fold_model_data['trend_slope'] * test_time_idx)
        daily = np.array([fold_model_data['daily_pattern'][hour % 24] 
                         for hour in test_dates.dt.hour])
        weekly = np.array([fold_model_data['weekly_pattern'][day % 7] 
                          for day in test_dates.dt.weekday])
        
        base_predictions = trend + daily + weekly
        
        # Calculate base model metrics
        base_metrics = self._calculate_performance_metrics(
            test_filtered, base_predictions, f'Base Model (Fold)', target_col
        )
        
        fold_metrics = {
            'base_rmse': base_metrics['rmse'],
            'base_mae': base_metrics['mae'],
            'base_r2': base_metrics['r2'],
            'base_rmse_percent': base_metrics['rmse_percent'],
            'base_mae_percent': base_metrics['mae_percent'],
            'base_mape': base_metrics['mape']
        }
        
        # Add Random Forest predictions if available
        if 'forest_model' in fold_model_data:
            # Create features for test data
            time_features = self._create_time_features(test_dates)
            extended_residuals = np.zeros(len(test_dates))
            lag_features = self._create_lag_features(extended_residuals)
            rolling_features = self._create_rolling_features(extended_residuals)
            
            all_features = self._combine_features(time_features, lag_features, rolling_features)
            
            # Ensure same features as training
            for feature in fold_model_data['feature_names']:
                if feature not in all_features.columns:
                    all_features[feature] = 0
            
            X_test = all_features[fold_model_data['feature_names']].values
            rf_predictions = fold_model_data['forest_model'].predict(X_test)
            combined_predictions = base_predictions + rf_predictions
            
            # Calculate combined model metrics
            combined_metrics = self._calculate_performance_metrics(
                test_filtered, combined_predictions, f'Combined Model (Fold)', target_col
            )
            
            fold_metrics.update({
                'combined_rmse': combined_metrics['rmse'],
                'combined_mae': combined_metrics['mae'],
                'combined_r2': combined_metrics['r2'],
                'combined_rmse_percent': combined_metrics['rmse_percent'],
                'combined_mae_percent': combined_metrics['mae_percent'],
                'combined_mape': combined_metrics['mape']
            })
        else:
            # Use boundary correction
            boundary_corrected = base_predictions + fold_model_data['boundary_correction']
            boundary_metrics = self._calculate_performance_metrics(
                test_filtered, boundary_corrected, f'Boundary Corrected (Fold)', target_col
            )
            
            fold_metrics.update({
                'boundary_rmse': boundary_metrics['rmse'],
                'boundary_mae': boundary_metrics['mae'],
                'boundary_r2': boundary_metrics['r2'],
                'boundary_rmse_percent': boundary_metrics['rmse_percent'],
                'boundary_mae_percent': boundary_metrics['mae_percent'],
                'boundary_mape': boundary_metrics['mape']
            })
        
        return fold_metrics
    
    def _aggregate_cv_results(self, fold_results, target_col):
        """Aggregate cross-validation results across folds."""
        # Extract metrics for each model type
        base_metrics = ['base_rmse', 'base_mae', 'base_r2', 'base_rmse_percent', 'base_mae_percent', 'base_mape']
        
        cv_metrics = {'target': target_col, 'n_folds': len(fold_results)}
        
        # Aggregate base model metrics
        for metric in base_metrics:
            values = [fold[metric] for fold in fold_results]
            cv_metrics[f'{metric}_mean'] = np.mean(values)
            cv_metrics[f'{metric}_std'] = np.std(values)
        
        # Aggregate combined/boundary metrics if available
        if 'combined_rmse' in fold_results[0]:
            combined_metrics = ['combined_rmse', 'combined_mae', 'combined_r2', 
                              'combined_rmse_percent', 'combined_mae_percent', 'combined_mape']
            for metric in combined_metrics:
                values = [fold[metric] for fold in fold_results]
                cv_metrics[f'{metric}_mean'] = np.mean(values)
                cv_metrics[f'{metric}_std'] = np.std(values)
        
        elif 'boundary_rmse' in fold_results[0]:
            boundary_metrics = ['boundary_rmse', 'boundary_mae', 'boundary_r2',
                               'boundary_rmse_percent', 'boundary_mae_percent', 'boundary_mape']
            for metric in boundary_metrics:
                values = [fold[metric] for fold in fold_results]
                cv_metrics[f'{metric}_mean'] = np.mean(values)
                cv_metrics[f'{metric}_std'] = np.std(values)
        
        return cv_metrics
    
    def _display_cv_results(self, cv_metrics, target_col):
        """Display cross-validation results in a formatted table."""
        print(f"\n📊 {cv_metrics['n_folds']}-Fold Cross-Validation Results for {target_col}")
        print("=" * 80)
        
        print(f"{'Model':<20} {'RMSE%':<15} {'MAE%':<15} {'R²':<15} {'MAPE%':<15}")
        print("-" * 80)
        
        # Base model results
        print(f"{'Base Model':<20} "
              f"{cv_metrics['base_rmse_percent_mean']:.2f}±{cv_metrics['base_rmse_percent_std']:.2f}    "
              f"{cv_metrics['base_mae_percent_mean']:.2f}±{cv_metrics['base_mae_percent_std']:.2f}    "
              f"{cv_metrics['base_r2_mean']:.3f}±{cv_metrics['base_r2_std']:.3f}    "
              f"{cv_metrics['base_mape_mean']:.2f}±{cv_metrics['base_mape_std']:.2f}")
        
        # Combined or boundary model results
        if 'combined_rmse_mean' in cv_metrics:
            print(f"{'Combined Model':<20} "
                  f"{cv_metrics['combined_rmse_percent_mean']:.2f}±{cv_metrics['combined_rmse_percent_std']:.2f}    "
                  f"{cv_metrics['combined_mae_percent_mean']:.2f}±{cv_metrics['combined_mae_percent_std']:.2f}    "
                  f"{cv_metrics['combined_r2_mean']:.3f}±{cv_metrics['combined_r2_std']:.3f}    "
                  f"{cv_metrics['combined_mape_mean']:.2f}±{cv_metrics['combined_mape_std']:.2f}")
            
            # Calculate improvement
            base_rmse = cv_metrics['base_rmse_percent_mean']
            combined_rmse = cv_metrics['combined_rmse_percent_mean']
            improvement = ((base_rmse - combined_rmse) / base_rmse) * 100
            
            print("-" * 80)
            print(f"🎯 Cross-Validation Summary:")
            print(f"   Average RMSE improvement: {improvement:+.2f}%")
            if improvement > 2:
                print(f"   ✅ Random Forest consistently improves performance")
            elif improvement > -2:
                print(f"   📊 Random Forest shows marginal improvement")
            else:
                print(f"   ⚠️ Random Forest may be overfitting or not beneficial")
        
        elif 'boundary_rmse_mean' in cv_metrics:
            print(f"{'Boundary Corrected':<20} "
                  f"{cv_metrics['boundary_rmse_percent_mean']:.2f}±{cv_metrics['boundary_rmse_percent_std']:.2f}    "
                  f"{cv_metrics['boundary_mae_percent_mean']:.2f}±{cv_metrics['boundary_mae_percent_std']:.2f}    "
                  f"{cv_metrics['boundary_r2_mean']:.3f}±{cv_metrics['boundary_r2_std']:.3f}    "
                  f"{cv_metrics['boundary_mape_mean']:.2f}±{cv_metrics['boundary_mape_std']:.2f}")
        
        print("-" * 80)
    
    # ============================================================================
    # BOUNDARY CORRECTION
    # ============================================================================
    
    def _apply_boundary_correction(self, base_predictions, dates, model_data):
        """Apply boundary correction using the specified method."""
        boundary_correction = model_data.get('boundary_correction', 0.0)
        
        if boundary_correction == 0.0:
            return base_predictions
        
        method = self.boundary_correction_method
        
        if method == 'fixed':
            corrected = base_predictions + boundary_correction
            if len(dates) <= 5:
                print(f"   🔗 Applied fixed boundary correction: {boundary_correction:+.4f}")
            
        elif method == 'decay':
            decay_rate = 0.95
            time_steps = np.arange(len(dates))
            decay_factors = decay_rate ** time_steps
            corrections = boundary_correction * decay_factors
            corrected = base_predictions + corrections
            
            if len(dates) <= 5:
                print(f"   📉 Applied decaying boundary correction: {boundary_correction:+.4f} → {corrections[-1]:+.4f}")
        
        elif method == 'trend':
            trend_slope = model_data.get('trend_slope', 0.0)
            time_steps = np.arange(len(dates))
            
            if boundary_correction > 0 and trend_slope > 0:
                reduction_rate = min(abs(trend_slope) * 10, 0.01)
                corrections = boundary_correction * np.exp(-reduction_rate * time_steps)
            elif boundary_correction < 0 and trend_slope < 0:
                reduction_rate = min(abs(trend_slope) * 10, 0.01)
                corrections = boundary_correction * np.exp(-reduction_rate * time_steps)
            else:
                decay_factors = 0.95 ** time_steps
                corrections = boundary_correction * decay_factors
            
            corrected = base_predictions + corrections
            
            if len(dates) <= 5:
                print(f"   📈 Applied trend-aware boundary correction: {boundary_correction:+.4f} → {corrections[-1]:+.4f}")
        
        else:
            corrected = base_predictions + boundary_correction
            print(f"   ⚠️ Unknown boundary correction method '{method}', using 'fixed'")
        
        return corrected
    
    def boundary_corrected_prediction(self, target_col, dates):
        """Generate predictions using base model + boundary correction (no Random Forest)."""
        if target_col not in self.models:
            raise ValueError(f"Model for '{target_col}' not fitted. Call fit() first.")
        
        dates = pd.DatetimeIndex(dates)
        model_data = self.models[target_col]
        
        # Get base model predictions
        base_pred = self.base_model_prediction(target_col, dates)
        
        # Apply boundary correction for smooth continuity
        return self._apply_boundary_correction(base_pred, dates, model_data)
    
    # ============================================================================
    # UNCERTAINTY MODELING - RF-BASED VARIANCE PREDICTION
    # ============================================================================
    
    def _calculate_local_variance(self, values, savgol_filtered, window_size=5, outlier_threshold=2.5):
        """
        Calculate local variance around each timestamp, ignoring extreme outliers.
        
        Args:
            values: Original raw values
            savgol_filtered: SavGol filtered values
            window_size: Window size for local variance calculation
            outlier_threshold: IQR multiplier for outlier removal
            
        Returns:
            np.array: Local variance at each timestamp
        """
        local_variances = np.full(len(values), np.nan)
        residuals = values - savgol_filtered
        
        half_window = window_size // 2
        
        for i in range(len(values)):
            # Define window bounds
            start_idx = max(0, i - half_window)
            end_idx = min(len(values), i + half_window + 1)
            
            window_residuals = residuals[start_idx:end_idx]
            
            # Remove extreme outliers using IQR method
            if len(window_residuals) >= 3:
                q1, q3 = np.percentile(window_residuals, [25, 75])
                iqr = q3 - q1
                lower_bound = q1 - outlier_threshold * iqr
                upper_bound = q3 + outlier_threshold * iqr
                
                # Keep only non-outlier residuals
                clean_residuals = window_residuals[
                    (window_residuals >= lower_bound) & (window_residuals <= upper_bound)
                ]
                
                if len(clean_residuals) >= 2:
                    local_variances[i] = np.var(clean_residuals, ddof=1)
                else:
                    # Fallback to window variance if too many outliers removed
                    local_variances[i] = np.var(window_residuals, ddof=1) if len(window_residuals) > 1 else 0
            else:
                local_variances[i] = np.var(window_residuals, ddof=1) if len(window_residuals) > 1 else 0
        
        # Fill any remaining NaN values with median local variance
        median_variance = np.nanmedian(local_variances)
        local_variances = np.where(np.isnan(local_variances), median_variance, local_variances)
        
        return local_variances
    
    def _fit_uncertainty_model(self, model_data, target_col):
        """Train Random Forest model to predict local variance/uncertainty."""
        print(f"   🎯 Training uncertainty prediction model for '{target_col}'...")
        
        dates = model_data['valid_dates']
        raw_values = model_data['valid_raw_values']
        filtered_values = model_data['valid_filtered_values']
        
        # Calculate local variance at each timestamp
        local_variances = self._calculate_local_variance(
            raw_values, filtered_values, 
            window_size=self.uncertainty_window_size,
            outlier_threshold=self.uncertainty_outlier_threshold
        )
        
        # Convert variance to standard deviation (uncertainty)
        local_uncertainties = np.sqrt(np.maximum(local_variances, 1e-8))  # Avoid sqrt of negative
        
        print(f"      Local uncertainty stats: mean={np.mean(local_uncertainties):.4f}, "
              f"std={np.std(local_uncertainties):.4f}")
        
        # Create features for uncertainty prediction
        time_features = self._create_time_features(dates)
        
        # Add additional features that might affect uncertainty
        additional_features = pd.DataFrame(index=range(len(dates)))
        additional_features['base_residual_abs'] = np.abs(model_data['residuals'])
        additional_features['trend_distance'] = np.abs(filtered_values - 
                                                     (model_data['trend_intercept'] + 
                                                      model_data['trend_slope'] * np.arange(len(filtered_values))))
        
        # Combine features
        uncertainty_features = self._combine_features(time_features, 
                                                    pd.DataFrame(index=range(len(dates))), 
                                                    additional_features)
        
        # Ensure consistent sample sizes
        min_len = min(len(uncertainty_features), len(local_uncertainties))
        X_uncertainty = uncertainty_features.iloc[:min_len].values
        y_uncertainty = local_uncertainties[:min_len]
        
        if min_len < 10:
            print(f"      ⚠️ Insufficient data for uncertainty model: {min_len} samples")
            model_data['uncertainty_model'] = None
            model_data['uncertainty_feature_names'] = []
            return
        
        # Train uncertainty Random Forest
        uncertainty_model = RandomForestRegressor(
            n_estimators=min(50, self.rf_n_trees),  # Smaller ensemble for uncertainty
            max_depth=min(5, self.rf_max_depth),     # Shallower trees for uncertainty
            criterion='squared_error',
            random_state=self.random_state,
            n_jobs=-1
        )
        
        uncertainty_model.fit(X_uncertainty, y_uncertainty)
        
        # Calculate uncertainty model performance
        uncertainty_predictions = uncertainty_model.predict(X_uncertainty)
        uncertainty_r2 = r2_score(y_uncertainty, uncertainty_predictions)
        uncertainty_mae = mean_absolute_error(y_uncertainty, uncertainty_predictions)
        
        print(f"      ✅ Uncertainty model trained:")
        print(f"         Uncertainty R²: {uncertainty_r2:.4f}")
        print(f"         Uncertainty MAE: {uncertainty_mae:.4f}")
        
        # Store uncertainty model
        model_data['uncertainty_model'] = uncertainty_model
        model_data['uncertainty_feature_names'] = uncertainty_features.columns.tolist()
        model_data['local_uncertainties'] = local_uncertainties
        model_data['uncertainty_baseline'] = np.mean(local_uncertainties)
    
    def _predict_uncertainty(self, target_col, dates):
        """Predict uncertainty for future dates using trained uncertainty RF model."""
        if target_col not in self.models:
            raise ValueError(f"Model for '{target_col}' not fitted. Call fit() first.")
        
        model_data = self.models[target_col]
        
        if 'uncertainty_model' not in model_data or model_data['uncertainty_model'] is None:
            # Fallback to baseline uncertainty
            baseline_uncertainty = model_data.get('uncertainty_baseline', model_data['residual_std'])
            return np.full(len(dates), baseline_uncertainty)
        
        dates = pd.DatetimeIndex(dates)
        
        # Create features for uncertainty prediction
        time_features = self._create_time_features(dates)
        
        # Add additional features (use zeros for future dates since we don't know residuals yet)
        additional_features = pd.DataFrame(index=range(len(dates)))
        additional_features['base_residual_abs'] = 0  # Unknown for future
        additional_features['trend_distance'] = 0     # Unknown for future
        
        # Combine features
        uncertainty_features = self._combine_features(time_features, 
                                                    pd.DataFrame(index=range(len(dates))),
                                                    additional_features)
        
        # Ensure we have the same features as training
        for feature in model_data['uncertainty_feature_names']:
            if feature not in uncertainty_features.columns:
                uncertainty_features[feature] = 0
        
        # Reorder columns to match training
        uncertainty_features = uncertainty_features[model_data['uncertainty_feature_names']]
        X_future = uncertainty_features.values
        
        # Predict uncertainty
        predicted_uncertainties = model_data['uncertainty_model'].predict(X_future)
        
        # Ensure uncertainty is positive and reasonable
        predicted_uncertainties = np.maximum(predicted_uncertainties, 
                                           model_data['residual_std'] * 0.1)  # Minimum uncertainty
        
        return predicted_uncertainties
    
    def _get_uncertainty_threshold(self, target_col):
        """Get absolute uncertainty threshold based on training data statistics."""
        model_data = self.models[target_col]
        
        # Calculate threshold as percentage of training data mean absolute value
        training_mean_abs = np.mean(np.abs(model_data['valid_filtered_values']))
        threshold = (self.uncertainty_threshold_percent / 100.0) * training_mean_abs
        
        return threshold
    
    def _find_uncertainty_cutoff(self, uncertainty_values, threshold):
        """Find the index where uncertainty first exceeds threshold."""
        exceeds_threshold = uncertainty_values > threshold
        
        if not np.any(exceeds_threshold):
            # Uncertainty never exceeds threshold
            return len(uncertainty_values)
        
        # Find first index where threshold is exceeded
        cutoff_idx = np.argmax(exceeds_threshold)
        return cutoff_idx
    
    # ============================================================================
    # MAIN FITTING AND PREDICTION METHODS
    # ============================================================================
    
    def fit(self, target_cols=None):
        """
        Fit the SavGol Prophet model for specified target columns on the FULL dataset.
        This gives you the best model trained on all available data for production use.
        """
        if self.df is None:
            raise ValueError("No data set. Call set_data() first or provide df in constructor.")
        
        if target_cols is None:
            target_cols = self.target_cols
        elif isinstance(target_cols, str):
            target_cols = [target_cols]
        
        invalid_cols = [col for col in target_cols if col not in self.target_cols]
        if invalid_cols:
            raise ValueError(f"Invalid target columns: {invalid_cols}. Available: {self.target_cols}")
        
        print(f"🎛️ Fitting SavGol Prophet on FULL dataset for {len(target_cols)} target(s)...")
        print(f"💡 Use eval() for honest performance metrics via cross-validation")
        
        for target_col in target_cols:
            print(f"\n📊 Processing target: '{target_col}'")
            
            dates = self.df[self.time_col]
            values = self.df[target_col].values
            
            filtered_values, valid_mask = self._apply_savitzky_golay_filter(values, target_col)
            
            valid_dates = dates[valid_mask]
            valid_raw_values = values[valid_mask]
            valid_filtered_values = filtered_values[valid_mask]
            
            if len(valid_filtered_values) < 10:
                print(f"   ⚠️ Insufficient valid data for {target_col}, skipping...")
                continue
            
            # Store coefficients and detect frequency
            savgol_coeffs, savgol_half_window = self._store_savgol_coefficients(valid_raw_values, target_col)
            time_freq = self._detect_time_frequency(valid_dates)
            
            # Fit base model on FULL valid dataset
            base_components = self._fit_base_model(valid_dates, valid_filtered_values)
            
            # Calculate base predictions and residuals on full dataset
            base_predictions = self._calculate_base_predictions(
                valid_dates, 
                base_components['trend_intercept'], 
                base_components['trend_slope'],
                base_components['daily_pattern'], 
                base_components['weekly_pattern']
            )
            residuals = valid_filtered_values - base_predictions
            
            # Calculate boundary correction from full dataset
            boundary_correction = 0.0
            if not self.use_forest_residual:
                last_base_prediction = base_predictions[-1]
                last_savgol_point = float(valid_filtered_values[-1])
                boundary_correction = last_savgol_point - last_base_prediction
                print(f"   🔗 Boundary correction calculated: {boundary_correction:.4f}")
            
            # Store model data
            model_data = {
                'valid_dates': valid_dates,
                'valid_raw_values': valid_raw_values,
                'valid_filtered_values': valid_filtered_values,
                'residuals': residuals,
                'last_filtered_point': float(valid_filtered_values[-1]),
                'last_valid_date': valid_dates.iloc[-1],
                'residual_std': np.std(residuals),
                'boundary_correction': boundary_correction,
                'savgol_coeffs_per_window': savgol_coeffs,
                'savgol_half_window': savgol_half_window,
                'time_frequency': time_freq,
                'date_to_index_map': {dt: i for i, dt in enumerate(valid_dates)},
                **base_components
            }
            
            # Fit Random Forest on FULL residuals (for production model)
            if self.use_forest_residual:
                self._fit_forest_residual_model(model_data, target_col)
            
            # Fit uncertainty prediction model
            self._fit_uncertainty_model(model_data, target_col)
            
            self.models[target_col] = model_data
            print(f"   ✅ Model fitted for '{target_col}' on full dataset")
        
        print(f"\n🎉 Full dataset training complete for {len(target_cols)} target(s)!")
        print(f"💡 Use model.eval() to get honest performance metrics via cross-validation")
        return self
    
    def predict(self, target_col, dates, use_residual=True):
        """Generate predictions for a target column."""
        if target_col not in self.models:
            raise ValueError(f"Model for '{target_col}' not fitted. Call fit() first.")
        
        dates = pd.DatetimeIndex(dates)
        model_data = self.models[target_col]
        
        # Get base model predictions
        base_pred = self.base_model_prediction(target_col, dates)
        
        if not use_residual:
            # When not using residual modeling, apply boundary correction for continuity
            return self._apply_boundary_correction(base_pred, dates, model_data)
        
        if self.use_forest_residual and 'forest_model' in model_data:
            # Use Random Forest residual predictions
            residual_pred = self.forest_residue_prediction(target_col, dates)
            return base_pred + residual_pred
        else:
            # Fall back to boundary correction when RF not available
            return self._apply_boundary_correction(base_pred, dates, model_data)
    
    def predict_with_uncertainty(self, target_col, dates, confidence_level=0.9, use_residual=True, apply_threshold=True):
        """
        Generate predictions with RF-predicted uncertainty intervals and optional threshold stopping.
        
        Args:
            target_col: Target column name
            dates: Future dates to predict
            confidence_level: Confidence level for uncertainty bands (default 0.9 = 90%)
            use_residual: Whether to use residual modeling
            apply_threshold: Whether to stop when uncertainty exceeds threshold
            
        Returns:
            dict: Contains 'prediction', 'uncertainty', 'lower', 'upper', 'valid_periods', 'cutoff_reason'
        """
        if target_col not in self.models:
            raise ValueError(f"Model for '{target_col}' not fitted. Call fit() first.")
        
        dates = pd.DatetimeIndex(dates)
        model_data = self.models[target_col]
        
        # Predict uncertainty using trained RF model
        uncertainty_values = self._predict_uncertainty(target_col, dates)
        
        # Apply uncertainty threshold if requested
        cutoff_idx = len(dates)  # Default: no cutoff
        cutoff_reason = "No cutoff applied"
        
        if apply_threshold:
            threshold = self._get_uncertainty_threshold(target_col)
            cutoff_idx = self._find_uncertainty_cutoff(uncertainty_values, threshold)
            
            if cutoff_idx < len(dates):
                cutoff_reason = f"RF-predicted uncertainty exceeded {self.uncertainty_threshold_percent:.1f}% threshold"
                print(f"🛑 Forecast stopped at period {cutoff_idx + 1}/{len(dates)}: {cutoff_reason}")
                print(f"   Predicted uncertainty: {uncertainty_values[cutoff_idx]:.4f} > Threshold: {threshold:.4f}")
        
        # Truncate dates and uncertainty to cutoff point
        valid_dates = dates[:cutoff_idx]
        valid_uncertainty = uncertainty_values[:cutoff_idx]
        
        if len(valid_dates) == 0:
            print("⚠️ No valid forecast periods - uncertainty threshold too low")
            return {
                'prediction': np.array([]),
                'uncertainty': np.array([]),
                'lower': np.array([]),
                'upper': np.array([]),
                'valid_periods': 0,
                'cutoff_reason': "Immediate uncertainty threshold exceeded",
                'dates': pd.DatetimeIndex([])
            }
        
        # Generate predictions for valid dates only
        prediction = self.predict(target_col, valid_dates, use_residual)
        
        # Calculate confidence intervals
        z_score = stats.norm.ppf((1 + confidence_level) / 2)
        margin = z_score * valid_uncertainty
        
        result = {
            'prediction': prediction,
            'uncertainty': valid_uncertainty,
            'lower': prediction - margin,
            'upper': prediction + margin,
            'valid_periods': len(valid_dates),
            'cutoff_reason': cutoff_reason,
            'dates': valid_dates,
            'uncertainty_threshold': self._get_uncertainty_threshold(target_col) if apply_threshold else None,
            'uncertainty_method': 'RF-predicted'
        }
        
        if apply_threshold and cutoff_idx < len(dates):
            print(f"📊 Forecast Summary:")
            print(f"   Requested periods: {len(dates)}")
            print(f"   Valid periods: {len(valid_dates)}")
            print(f"   Uncertainty method: RF-predicted from local variance")
            print(f"   Final uncertainty: {valid_uncertainty[-1]:.4f}")
            if len(valid_dates) > 1:
                uncertainty_change = (valid_uncertainty[-1] / valid_uncertainty[0] - 1) * 100
                print(f"   Uncertainty change: {uncertainty_change:+.1f}%")
        
        return result
    
    # ============================================================================
    # INTERPOLATION
    # ============================================================================
    
    def interpolate(self, target_col, start, end, freq=None):
        """Interpolate values between start and end dates using stored SavGol coefficients."""
        if target_col not in self.models:
            raise ValueError(f"Model for '{target_col}' not fitted. Call fit() first.")
        
        model_data = self.models[target_col]
        
        if 'savgol_coeffs_per_window' not in model_data:
            raise ValueError(f"SavGol coefficients not stored for '{target_col}'")
        
        start, end = pd.to_datetime(start), pd.to_datetime(end)
        train_start = model_data['valid_dates'].iloc[0]
        train_end = model_data['valid_dates'].iloc[-1]
        
        if start < train_start or end > train_end:
            raise ValueError(
                f"Interpolation range [{start}–{end}] must be within training period "
                f"[{train_start}–{train_end}]. Use predict() for future dates."
            )
        
        if freq is None:
            freq = model_data['time_frequency']
        else:
            freq = pd.Timedelta(freq)
        
        interp_dates = pd.date_range(start, end, freq=freq)
        print(f"   🔍 Interpolating {len(interp_dates)} points for {target_col}")
        
        coeffs = model_data['savgol_coeffs_per_window']
        valid_dates = model_data['valid_dates']
        date_to_idx = model_data['date_to_index_map']
        
        interpolated_values = []
        
        for dt in interp_dates:
            if dt in date_to_idx:
                idx = date_to_idx[dt]
            else:
                time_deltas = np.abs(valid_dates - dt)
                idx = int(np.argmin(time_deltas))
            
            poly_coeffs = coeffs[idx]
            reference_date = valid_dates.iloc[idx]
            time_delta = dt - reference_date
            delta_in_freq_units = time_delta / freq
            
            interpolated_value = np.polyval(poly_coeffs, delta_in_freq_units)
            interpolated_values.append(interpolated_value)
        
        result = pd.Series(interpolated_values, index=interp_dates, name=f'{target_col}_interpolated')
        print(f"   ✅ Interpolation complete: {len(result)} values")
        
        return result
    
    # ============================================================================
    # VISUALIZATION AND ANALYSIS
    # ============================================================================
    
    def get_feature_importance(self, target_col):
        """Get Random Forest feature importance for a target column."""
        if target_col not in self.models:
            raise ValueError(f"Model for '{target_col}' not fitted. Call fit() first.")
        
        if not self.use_forest_residual or 'feature_importance' not in self.models[target_col]:
            print(f"❌ Random Forest model not available for '{target_col}'")
            return None
        
        return self.models[target_col]['feature_importance'].copy()
    
    def plot_feature_importance(self, target_col, top_n=15, figsize=(12, 8)):
        """Plot Random Forest feature importance for residuals."""
        importance_df = self.get_feature_importance(target_col)
        
        if importance_df is None:
            return
        
        plt.figure(figsize=figsize)
        
        top_features = importance_df.head(top_n)
        colors = plt.cm.viridis(np.linspace(0, 1, len(top_features)))
        
        bars = plt.barh(range(len(top_features)), top_features['importance'], color=colors)
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('Feature Importance')
        plt.title(f'Top {top_n} Random Forest Features for Residual Modeling: {target_col}')
        plt.gca().invert_yaxis()
        plt.grid(True, alpha=0.3, axis='x')
        
        # Add value labels on bars
        for i, (bar, importance) in enumerate(zip(bars, top_features['importance'])):
            plt.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2, 
                    f'{importance:.3f}', va='center', fontsize=9)
        
        plt.tight_layout()
        
        plot_filename = f'{target_col}_residual_feature_importance.png'
        plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
        print(f"📊 Saved residual feature importance plot: '{plot_filename}'")
        
        plt.show()
        return plt.gca()
    
    def plot_uncertainty_model(self, target_col, figsize=(12, 8)):
        """Plot uncertainty model performance and local variance patterns."""
        if target_col not in self.models:
            raise ValueError(f"Model for '{target_col}' not fitted. Call fit() first.")
        
        model_data = self.models[target_col]
        
        if 'uncertainty_model' not in model_data or model_data['uncertainty_model'] is None:
            print(f"❌ Uncertainty model not available for '{target_col}'")
            return
        
        dates = model_data['valid_dates']
        local_uncertainties = model_data['local_uncertainties']
        
        # Predict uncertainty on training data to show model performance
        predicted_uncertainties = self._predict_uncertainty(target_col, dates)
        
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        
        # 1. Local uncertainty over time
        ax1 = axes[0, 0]
        ax1.plot(dates, local_uncertainties, color='blue', alpha=0.7, label='Actual Local Uncertainty')
        ax1.plot(dates, predicted_uncertainties, color='red', alpha=0.7, label='RF Predicted Uncertainty')
        ax1.set_title('Local Uncertainty Over Time')
        ax1.set_ylabel('Uncertainty (Std Dev)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Actual vs Predicted uncertainty scatter
        ax2 = axes[0, 1]
        ax2.scatter(local_uncertainties, predicted_uncertainties, alpha=0.6, s=8)
        
        # Perfect prediction line
        min_val = min(np.min(local_uncertainties), np.min(predicted_uncertainties))
        max_val = max(np.max(local_uncertainties), np.max(predicted_uncertainties))
        ax2.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8, label='Perfect Prediction')
        
        # Calculate R²
        uncertainty_r2 = r2_score(local_uncertainties, predicted_uncertainties)
        ax2.set_title(f'Actual vs Predicted Uncertainty (R² = {uncertainty_r2:.3f})')
        ax2.set_xlabel('Actual Local Uncertainty')
        ax2.set_ylabel('Predicted Uncertainty')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. Uncertainty distribution
        ax3 = axes[1, 0]
        ax3.hist(local_uncertainties, bins=30, alpha=0.7, color='blue', label='Actual', density=True)
        ax3.hist(predicted_uncertainties, bins=30, alpha=0.7, color='red', label='Predicted', density=True)
        ax3.set_title('Uncertainty Distribution')
        ax3.set_xlabel('Uncertainty Value')
        ax3.set_ylabel('Density')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Residuals of uncertainty model
        ax4 = axes[1, 1]
        uncertainty_residuals = local_uncertainties - predicted_uncertainties
        ax4.scatter(predicted_uncertainties, uncertainty_residuals, alpha=0.6, s=8)
        ax4.axhline(y=0, color='r', linestyle='--', alpha=0.8)
        ax4.set_title('Uncertainty Model Residuals')
        ax4.set_xlabel('Predicted Uncertainty')
        ax4.set_ylabel('Residual (Actual - Predicted)')
        ax4.grid(True, alpha=0.3)
        
        plt.suptitle(f'Uncertainty Model Analysis: {target_col}', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        # Save plot
        plot_filename = f'{target_col}_uncertainty_model_analysis.png'
        plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
        print(f"📊 Saved uncertainty model analysis: '{plot_filename}'")
        
        # Print uncertainty model stats
        uncertainty_mae = mean_absolute_error(local_uncertainties, predicted_uncertainties)
        uncertainty_rmse = np.sqrt(mean_squared_error(local_uncertainties, predicted_uncertainties))
        
        print(f"\n🎯 Uncertainty Model Performance:")
        print(f"   R²: {uncertainty_r2:.4f}")
        print(f"   MAE: {uncertainty_mae:.4f}")
        print(f"   RMSE: {uncertainty_rmse:.4f}")
        print(f"   Mean actual uncertainty: {np.mean(local_uncertainties):.4f}")
        print(f"   Std actual uncertainty: {np.std(local_uncertainties):.4f}")
        
        plt.show()
        return fig, axes
        """Plot Random Forest feature importance for residuals."""
        importance_df = self.get_feature_importance(target_col)
        
        if importance_df is None:
            return
        
        plt.figure(figsize=figsize)
        
        top_features = importance_df.head(top_n)
        colors = plt.cm.viridis(np.linspace(0, 1, len(top_features)))
        
        bars = plt.barh(range(len(top_features)), top_features['importance'], color=colors)
        plt.yticks(range(len(top_features)), top_features['feature'])
        plt.xlabel('Feature Importance')
        plt.title(f'Top {top_n} Random Forest Features for Residual Modeling: {target_col}')
        plt.gca().invert_yaxis()
        plt.grid(True, alpha=0.3, axis='x')
        
        # Add value labels on bars
        for i, (bar, importance) in enumerate(zip(bars, top_features['importance'])):
            plt.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2, 
                    f'{importance:.3f}', va='center', fontsize=9)
        
        plt.tight_layout()
        
        plot_filename = f'{target_col}_residual_feature_importance.png'
        plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
        print(f"📊 Saved residual feature importance plot: '{plot_filename}'")
        
        plt.show()
        return plt.gca()
    
    def plot(self, target_col, forecast_periods=168, figsize=(16, 12)):
        """Plot comprehensive results for a target column."""
        if target_col not in self.models:
            raise ValueError(f"Model for '{target_col}' not fitted. Call fit() first.")
        
        model_data = self.models[target_col]
        
        last_date = model_data['last_valid_date']
        freq = model_data['time_frequency']
        
        forecast_dates = pd.date_range(
            start=last_date + pd.Timedelta(freq),
            periods=forecast_periods,
            freq=freq
        )
        
        base_predictions_train = self.base_model_prediction(target_col)
        forecast_result = self.predict_with_uncertainty(target_col, forecast_dates)
        
        fig, axes = plt.subplots(2, 3, figsize=figsize)
        
        colors = {
            'raw': '#FF69B4',
            'filtered': '#808080',
            'base_model': '#4169E1',
            'residual': '#FF8C00',
            'final': '#2E8B57',
            'confidence': '#98FB98'
        }
        
        # 1. Raw data and SavGol filter
        ax1 = axes[0, 0]
        ax1.scatter(model_data['valid_dates'], model_data['valid_raw_values'], 
                   color=colors['raw'], alpha=0.6, s=12, label='Raw Data')
        ax1.plot(model_data['valid_dates'], model_data['valid_filtered_values'], 
                color=colors['filtered'], linewidth=2, label='SavGol Filter')
        ax1.set_title(f'Raw Data → SavGol Filter')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Base model vs SavGol
        ax2 = axes[0, 1]
        ax2.plot(model_data['valid_dates'], model_data['valid_filtered_values'], 
                color=colors['filtered'], linewidth=2, label='SavGol Target')
        ax2.plot(model_data['valid_dates'], base_predictions_train, 
                color=colors['base_model'], linewidth=2, label='Base Model', linestyle='--')
        ax2.plot(model_data['valid_dates'], model_data['residuals'], 
                color=colors['residual'], linewidth=1, alpha=0.7, label='Residuals')
        ax2.set_title('Base Model vs Target (with Residuals)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. Feature importance for residuals
        ax3 = axes[0, 2]
        if self.use_forest_residual and 'feature_importance' in model_data:
            top_features = model_data['feature_importance'].head(10)
            bars = ax3.barh(range(len(top_features)), top_features['importance'])
            ax3.set_yticks(range(len(top_features)))
            ax3.set_yticklabels(top_features['feature'], fontsize=8)
            ax3.set_xlabel('Importance')
            ax3.set_title('Top 10 Residual Features')
            ax3.invert_yaxis()
        else:
            ax3.text(0.5, 0.5, 'Random Forest\nnot available', 
                    transform=ax3.transAxes, ha='center', va='center', fontsize=12)
            ax3.set_title('Residual Features')
        ax3.grid(True, alpha=0.3)
        
        # 4. Performance comparison placeholder
        ax4 = axes[1, 0]
        ax4.text(0.5, 0.5, 'Use eval() for\nperformance metrics', 
                transform=ax4.transAxes, ha='center', va='center', fontsize=12)
        ax4.set_title('Performance Metrics')
        ax4.grid(True, alpha=0.3)
        
        # 5. Residual analysis
        ax5 = axes[1, 1]
        if 'residuals' in model_data:
            ax5.hist(model_data['residuals'], bins=30, alpha=0.7, color=colors['residual'])
            ax5.axvline(np.mean(model_data['residuals']), color='red', linestyle='--', 
                       label=f'Mean: {np.mean(model_data["residuals"]):.3f}')
            ax5.axvline(np.std(model_data['residuals']), color='orange', linestyle='--', 
                       label=f'Std: {np.std(model_data["residuals"]):.3f}')
            ax5.set_xlabel('Residual Value')
            ax5.set_ylabel('Frequency')
            ax5.set_title('Residual Distribution')
            ax5.legend()
        ax5.grid(True, alpha=0.3)
        
        # 6. Final forecast
        ax6 = axes[1, 2]
        ax6.plot(model_data['valid_dates'][-50:], model_data['valid_filtered_values'][-50:], 
                color=colors['filtered'], linewidth=2, label='Historical', alpha=0.8)
        ax6.scatter([last_date], [model_data['last_filtered_point']], 
                   color='red', s=100, label='Last Point', zorder=10)
        
        if len(forecast_result['prediction']) > 0:
            # Use the valid dates from uncertainty analysis
            forecast_dates_valid = forecast_result['dates']
            extended_dates = pd.DatetimeIndex([last_date] + list(forecast_dates_valid))
            extended_predictions = np.array([model_data['last_filtered_point']] + 
                                          list(forecast_result['prediction']))
            
            # Determine prediction method used
            if self.use_forest_residual and 'forest_model' in model_data:
                model_type = "RF Enhanced"
                line_style = '--'
            else:
                model_type = "Boundary Corrected"
                boundary_corr = model_data.get('boundary_correction', 0.0)
                model_type += f" (+{boundary_corr:.3f})"
                line_style = ':'
            
            ax6.plot(extended_dates, extended_predictions, 
                    color=colors['final'], linewidth=3, label=f'{model_type} Forecast', 
                    linestyle=line_style)
            
            ax6.fill_between(forecast_dates_valid, 
                           forecast_result['lower'],
                           forecast_result['upper'],
                           color=colors['confidence'], alpha=0.3, label='Confidence Band')
            
            # Add cutoff information if forecast was truncated
            if forecast_result['valid_periods'] < forecast_periods:
                ax6.axvline(forecast_dates_valid[-1], color='orange', linestyle=':', alpha=0.7,
                           label=f'Uncertainty Cutoff ({forecast_result["uncertainty_method"]})')
                
                # Add text annotation about cutoff
                ax6.text(0.02, 0.98, f"Cutoff: {forecast_result['cutoff_reason']}", 
                        transform=ax6.transAxes, va='top', ha='left', 
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='orange', alpha=0.7),
                        fontsize=8)
        
        ax6.set_title(f'Forecast (Uncertainty: RF-predicted, Threshold: {self.uncertainty_threshold_percent}%)')
        ax6.legend()
        ax6.grid(True, alpha=0.3)
        
        # Update main title to reflect prediction method
        if self.use_forest_residual and any('forest_model' in self.models[col] for col in [target_col]):
            model_type = "with Random Forest Residuals"
        else:
            model_type = "with Boundary Correction"
        
        plt.suptitle(f'SavGol Prophet ({model_type}): {target_col}', 
                    fontsize=16, fontweight='bold')
        
        plt.tight_layout()
        
        plot_filename = f'{target_col}_complete_analysis.png'
        plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
        print(f"📊 Saved complete analysis plot: '{plot_filename}'")
        
        plt.show()
        return fig, axes
    
    def analyze_uncertainty_impact(self, target_col, forecast_periods=168, threshold_range=[1, 3, 5, 10, 15]):
        """
        Analyze how different uncertainty thresholds affect forecast length.
        
        Args:
            target_col: Target column name
            forecast_periods: Number of periods to attempt forecasting
            threshold_range: List of threshold percentages to test
            
        Returns:
            pd.DataFrame: Summary of valid periods for each threshold
        """
        if target_col not in self.models:
            raise ValueError(f"Model for '{target_col}' not fitted. Call fit() first.")
        
        model_data = self.models[target_col]
        last_date = model_data['last_valid_date']
        freq = model_data['time_frequency']
        
        forecast_dates = pd.date_range(
            start=last_date + pd.Timedelta(freq),
            periods=forecast_periods,
            freq=freq
        )
        
        results = []
        
        print(f"🔍 Analyzing uncertainty impact for {target_col}")
        print(f"📊 Testing {len(threshold_range)} threshold levels over {forecast_periods} periods")
        print("-" * 60)
        
        for threshold in threshold_range:
            # Temporarily change threshold
            original_threshold = self.uncertainty_threshold_percent
            self.uncertainty_threshold_percent = threshold
            
            # Get forecast with this threshold
            forecast_result = self.predict_with_uncertainty(
                target_col, forecast_dates, apply_threshold=True
            )
            
            # Restore original threshold
            self.uncertainty_threshold_percent = original_threshold
            
            valid_periods = forecast_result['valid_periods']
            percentage_complete = (valid_periods / forecast_periods) * 100
            
            if valid_periods > 0:
                final_uncertainty = forecast_result['uncertainty'][-1]
                uncertainty_growth = (final_uncertainty / forecast_result['uncertainty'][0] - 1) * 100
            else:
                final_uncertainty = 0
                uncertainty_growth = 0
            
            results.append({
                'threshold_percent': threshold,
                'valid_periods': valid_periods,
                'percentage_complete': percentage_complete,
                'final_uncertainty': final_uncertainty,
                'uncertainty_growth_percent': uncertainty_growth,
                'cutoff_reason': forecast_result['cutoff_reason']
            })
            
            print(f"Threshold {threshold:2.0f}%: {valid_periods:3d}/{forecast_periods} periods ({percentage_complete:5.1f}%)")
        
        df_results = pd.DataFrame(results)
        
        print("-" * 60)
        print(f"💡 Summary:")
        print(f"   Uncertainty method: RF-predicted from local variance")
        print(f"   Recommended threshold: {self.uncertainty_threshold_percent}% (current setting)")
        
        # Find best threshold that gives at least 50% of desired forecast
        suitable_thresholds = df_results[df_results['percentage_complete'] >= 50.0]
        if len(suitable_thresholds) > 0:
            best_threshold = suitable_thresholds.iloc[0]['threshold_percent']
            print(f"   For ≥50% forecast length: {best_threshold}% threshold")
        
        return df_results
    
    # ============================================================================
    # UTILITY METHODS
    # ============================================================================
    
    def debug_info(self, target_col):
        """Print debug information for a fitted target."""
        if target_col not in self.models:
            print(f"❌ Model for '{target_col}' not fitted")
            return
        
        model_data = self.models[target_col]
        
        print(f"🔍 Debug Info for {target_col}")
        print("=" * 40)
        print(f"Valid dates: {len(model_data['valid_dates'])}")
        print(f"Valid raw values: {len(model_data['valid_raw_values'])}")
        print(f"Valid filtered values: {len(model_data['valid_filtered_values'])}")
        print(f"Residuals: {len(model_data['residuals'])}")
        print(f"Time frequency: {model_data['time_frequency']}")
        print(f"Boundary correction: {model_data.get('boundary_correction', 0.0):.4f}")
        print(f"Random Forest enabled: {self.use_forest_residual}")
        print(f"Uncertainty modeling: RF-predicted from local variance")
        print(f"Uncertainty threshold: {self.uncertainty_threshold_percent}%")
        print(f"Uncertainty window size: {self.uncertainty_window_size}")
        print(f"Fitted on full dataset: True")
        
        if 'feature_names' in model_data:
            print(f"RF features: {len(model_data['feature_names'])}")
            print(f"Top 5 features: {model_data['feature_names'][:5]}")
        
        if 'uncertainty_model' in model_data and model_data['uncertainty_model'] is not None:
            print(f"Uncertainty model: ✅ Trained with {len(model_data['uncertainty_feature_names'])} features")
            print(f"Baseline uncertainty: {model_data.get('uncertainty_baseline', 0):.4f}")
        else:
            print(f"Uncertainty model: ❌ Not available, using fallback")
        
        # Show uncertainty threshold in absolute terms
        threshold = self._get_uncertainty_threshold(target_col)
        training_mean = np.mean(np.abs(model_data['valid_filtered_values']))
        print(f"Uncertainty threshold (absolute): {threshold:.4f}")
        print(f"Training data mean abs value: {training_mean:.4f}")
        
        print(f"💡 Use eval() for honest performance metrics via cross-validation")
        print(f"💡 Use analyze_uncertainty_impact() to test different thresholds")


# Simple demo
if __name__ == "__main__":
    print("🌡️ SavGolProphet Demo with Cross-Validation")
    print("=" * 45)
    
    try:
        # Load ATM data
        #df = pd.read_csv(os.getcwd()+'/atm_data2.csv', skiprows=3)
        df = pd.read_csv(os.getcwd()+'/demo_multitarget_timeseries.csv', skiprows=0)
        print(f"📊 Loaded data: {df.shape}")
        
        # Demo 1: With Random Forest + Cross-Validation
        #print("\n🌳 Demo 1: Random Forest with Cross-Validation")
        #print("-" * 50)
        model_rf = SavGolProphet(df=df, use_forest_residual=True,uncertainty_threshold_percent=15)
        
        # Fit on full dataset (production model)
        model_rf.fit()
        
        # Evaluate with cross-validation (honest metrics)
        #print("\n📊 Cross-Validation Evaluation:")
        #cv_results_rf = model_rf.eval(k_folds=5)
        
        target = model_rf.target_cols
        #forecast_dates = pd.date_range(start="2025-06-08 01:00:00", periods=168, freq='1H')
        #print(model_rf.predict_with_uncertainty(target_col=target[0],dates=forecast_dates))
        
        print(f"✅ RF Demo completed for: {target}")
        for t in target:
            # Visualize production model
            model_rf.plot(t)
            if model_rf.use_forest_residual:
                model_rf.plot_feature_importance(t)
            # Show uncertainty model performance
            model_rf.plot_uncertainty_model(t)
        

        """
        # Demo 2: Boundary Correction + Cross-Validation
        print(f"\n🔗 Demo 2: Boundary Correction with Cross-Validation")
        print("-" * 55)
        model_bc = SavGolProphet(df=df, use_forest_residual=False)
        
        # Fit on full dataset
        model_bc.fit()
        
        # Evaluate with cross-validation
        print("\n📊 Cross-Validation Evaluation:")
        cv_results_bc = model_bc.eval(k_folds=5)
        
        print(f"✅ Boundary Correction Demo completed")
        model_bc.plot(target)
        
        print(f"\n✅ Complete demo with cross-validation finished!")
        """  
    except FileNotFoundError:
        print("❌ ATM data file 'atm_data2.csv' not found")
        print("💡 Place your CSV file in the same directory and run again")
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()