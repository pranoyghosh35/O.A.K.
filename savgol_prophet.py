import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.signal import savgol_filter, find_peaks
from scipy.interpolate import UnivariateSpline
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, cross_val_score, TimeSeriesSplit
from sklearn.metrics import mean_squared_error
import warnings
warnings.filterwarnings('ignore')

# Try to import XGBoost, fall back to Random Forest if not available
try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    print("XGBoost not available. Will use Random Forest only.")
    XGBOOST_AVAILABLE = False

class SavGolProphet:
    """
    A comprehensive time series forecasting class using Savitzky-Golay filtering with tree models.
    
    This class combines signal processing (Savitzky-Golay) with machine learning (Random Forest/XGBoost)
    for robust time series forecasting. Features include:
    - Automatic timestamp detection and data cleaning
    - Individual window size optimization per target column
    - Irregular interval handling with resampling
    - Smart polynomial coefficient selection for interpolation
    - Tree model integration with hyperparameter tuning
    - Comprehensive visualization and forecasting capabilities
    """
    
    def __init__(self, df, target_cols=None, poly_savgol=3, window_size=None, threshold=0.10):
        """
        Initialize SavGolProphet with data preprocessing and parameter optimization.
        
        Parameters:
        -----------
        df : pandas.DataFrame
            Input dataframe with time series data
        target_cols : list, optional
            List of column names to use as targets. If None, auto-detects based on variance
        poly_savgol : int, default=3
            Order of polynomial for Savitzky-Golay filter
        window_size : int, optional
            Window size for Savitzky-Golay filter. If None, auto-optimizes individually per column
        threshold : float, default=0.10
            Threshold for change point reduction (10% default)
        """
        self.df = df.copy()
        self.poly_savgol = poly_savgol
        self.threshold = threshold
        self.user_window_size = window_size
        
        # Step 1: Detect and clean timestamp column
        self._detect_timestamp_column()
        self._clean_timestamp_data()
        
        # Step 2: Detect target columns
        self._detect_target_columns(target_cols)
        
        # Step 3: Handle irregular intervals by resampling
        self._resample_data()
        
        # Step 4: Optimize window size individually for each target column
        if window_size is None:
            self.window_sizes = {}
            print(f"\n{'='*60}")
            print(f"INDIVIDUAL WINDOW SIZE OPTIMIZATION FOR EACH TARGET COLUMN")
            print(f"{'='*60}")
            
            for col in self.target_cols:
                print(f"\n🎯 OPTIMIZING FOR COLUMN: {col}")
                print(f"{'='*40}")
                self.window_sizes[col] = self._optimize_window_size_for_column(col)
        else:
            # Use same window size for all columns if specified
            self.window_sizes = {col: window_size for col in self.target_cols}
            
        # Step 5: Apply Savitzky-Golay filter with individual window sizes
        self._apply_savgol_filter()
        
        print(f"\n{'='*60}")
        print(f"SavGolProphet initialized successfully!")
        print(f"{'='*60}")
        print(f"Timestamp column: {self.timestamp_col}")
        print(f"Target columns: {self.target_cols}")
        print(f"Original data points: {len(self.df_original)}")
        print(f"Resampled data points: {len(self.df)}")
        print(f"Detected frequency: {self.freq}")
        print(f"Optimized window sizes by column:")
        for col, ws in self.window_sizes.items():
            print(f"  {col}: {ws}")
        print(f"Polynomial order: {self.poly_savgol}")
        
    def _detect_timestamp_column(self):
        """Detect timestamp column by attempting datetime conversion."""
        timestamp_candidates = []
        
        for col in self.df.columns:
            try:
                # Try to convert to datetime
                pd.to_datetime(self.df[col], errors='raise')
                timestamp_candidates.append(col)
            except:
                continue
                
        if not timestamp_candidates:
            # If no direct conversion works, try coercing
            for col in self.df.columns:
                converted = pd.to_datetime(self.df[col], errors='coerce')
                if converted.notna().sum() > len(self.df) * 0.5:  # At least 50% valid dates
                    timestamp_candidates.append(col)
                    
        if not timestamp_candidates:
            raise ValueError("No timestamp column detected. Please ensure your dataframe has a datetime column.")
            
        # Use the first candidate or the one with 'time', 'date' in name
        self.timestamp_col = timestamp_candidates[0]
        for col in timestamp_candidates:
            if any(keyword in col.lower() for keyword in ['time', 'date', 'timestamp']):
                self.timestamp_col = col
                break
                
    def _clean_timestamp_data(self):
        """Clean timestamp data by converting and removing NaT values."""
        # Convert to datetime
        self.df[self.timestamp_col] = pd.to_datetime(self.df[self.timestamp_col], errors='coerce')
        
        # Remove rows with NaT timestamps
        initial_rows = len(self.df)
        self.df = self.df.dropna(subset=[self.timestamp_col])
        removed_rows = initial_rows - len(self.df)
        
        if removed_rows > 0:
            print(f"Removed {removed_rows} rows with invalid timestamps")
            
        # Sort by timestamp in ascending order
        self.df = self.df.sort_values(self.timestamp_col, ascending=True).reset_index(drop=True)
        
        # Store original dataframe before resampling
        self.df_original = self.df.copy()
        
        # Detect frequency
        self._detect_frequency()
        
    def _detect_frequency(self):
        """Detect the minimum frequency of the time series for resampling."""
        if len(self.df) > 1:
            time_diffs = self.df[self.timestamp_col].diff().dropna()
            # Find minimum time difference for resampling
            self.min_freq = time_diffs.min()
            self.freq = self.min_freq
            
            # Convert to pandas frequency string for resampling
            if self.min_freq.total_seconds() >= 86400:  # >= 1 day
                self.freq_str = f"{int(self.min_freq.total_seconds() // 86400)}D"
            elif self.min_freq.total_seconds() >= 3600:  # >= 1 hour
                self.freq_str = f"{int(self.min_freq.total_seconds() // 3600)}H"
            elif self.min_freq.total_seconds() >= 60:  # >= 1 minute
                self.freq_str = f"{int(self.min_freq.total_seconds() // 60)}T"
            else:  # seconds
                self.freq_str = f"{int(self.min_freq.total_seconds())}S"
                
            print(f"Detected minimum frequency: {self.freq_str}")
        else:
            self.freq = pd.Timedelta(days=1)  # Default to daily
            self.freq_str = "D"
            
    def _resample_data(self):
        """Resample data to regular intervals using minimum frequency."""
        if len(self.df) <= 1:
            return
            
        # Set timestamp as index for resampling
        self.df.set_index(self.timestamp_col, inplace=True)
        
        # Create regular time grid
        start_time = self.df.index.min()
        end_time = self.df.index.max()
        regular_index = pd.date_range(start=start_time, end=end_time, freq=self.freq_str)
        
        # Reindex to regular grid
        self.df = self.df.reindex(regular_index)
        
        # Reset index to make timestamp a column again
        self.df.reset_index(inplace=True)
        self.df.rename(columns={'index': self.timestamp_col}, inplace=True)
        
        # Fill missing values using interpolation for initial setup
        numeric_cols = [col for col in self.target_cols if col in self.df.columns]
        for col in numeric_cols:
            # Use linear interpolation as initial fill, will be improved by Savgol later
            self.df[col] = self.df[col].interpolate(method='linear', limit_direction='both')
            
        print(f"Resampled from {len(self.df_original)} to {len(self.df)} data points")
            
    def _detect_target_columns(self, target_cols):
        """Detect target columns based on variance criteria."""
        if target_cols is not None:
            self.target_cols = target_cols
        else:
            self.target_cols = []
            numeric_cols = self.df.select_dtypes(include=[np.number]).columns
            
            for col in numeric_cols:
                if col == self.timestamp_col:
                    continue
                    
                values = self.df[col].dropna()
                if len(values) > 0:
                    mean_val = values.mean()
                    var_val = values.var()
                    
                    # Check if variance > 5% of mean
                    if mean_val != 0 and var_val > 0.05 * abs(mean_val):
                        self.target_cols.append(col)
                        
        if not self.target_cols:
            raise ValueError("No suitable target columns found with sufficient variance.")
            
    def _optimize_window_size_for_column(self, column):
        """Optimize window size for a specific column based on change point analysis."""
        data = self.df[column].dropna().values
        
        if len(data) < 5:
            return min(3, len(data)) if len(data) >= 3 else 3
            
        # Start with minimum window size
        min_window = min(5, len(data) // 4)
        if min_window % 2 == 0:  # Ensure odd number
            min_window += 1
        
        if len(data) < min_window:
            return min_window
            
        # Calculate initial change points
        initial_change_points = self._calculate_change_points(data, min_window)
        target_change_points = initial_change_points * (1 - self.threshold)
        
        print(f"Data points available: {len(data)}")
        print(f"Starting window size: {min_window}")
        print(f"Initial discontinuities detected: {initial_change_points}")
        print(f"Target discontinuities (reduce by {self.threshold*100}%): {target_change_points:.1f}")
        print(f"Optimization process:")
        
        current_window = min_window
        step_size = 5
        iteration = 0
        
        while current_window < len(data):
            current_change_points = self._calculate_change_points(data, current_window)
            iteration += 1
            
            print(f"  Window {current_window:2d}: {current_change_points:2d} discontinuities")
            
            if current_change_points <= target_change_points:
                print(f"✓ Optimal window size found: {current_window}")
                print(f"✓ Discontinuities reduced from {initial_change_points} to {current_change_points}")
                return current_window
                
            current_window += step_size
            
            # Switch to step size of 2 after some iterations
            if current_window > min_window + 20:
                step_size = 2
                
            # Ensure odd window size
            if current_window % 2 == 0:
                current_window += 1
                
            # Prevent infinite loops
            if iteration > 50:
                print(f"⚠ Max iterations reached. Using window size: {current_window - step_size}")
                break
                
        # Return the last valid window size
        final_window = min(current_window - step_size, len(data) - 1) if len(data) > min_window else min_window
        print(f"✓ Final window size: {final_window}")
        return final_window if final_window >= 3 else 3
    
    def _calculate_change_points(self, data, window_size, verbose=False):
        """
        Calculate number of change points (discontinuities) in smoothed data.
        
        Parameters:
        -----------
        data : array-like
            Time series data
        window_size : int
            Window size for Savitzky-Golay filter
        verbose : bool, default=False
            Whether to print detailed discontinuity detection info
            
        Returns:
        --------
        int : Number of discontinuities detected
        """
        if len(data) < window_size:
            return 0
            
        try:
            # Apply Savitzky-Golay smoothing
            smoothed = savgol_filter(data, window_size, self.poly_savgol)
            
            # Calculate first and second derivatives to find change points
            first_derivative = np.gradient(smoothed)
            second_derivative = np.gradient(first_derivative)
            
            # Find peaks in absolute second derivative (discontinuities)
            abs_second_derivative = np.abs(second_derivative)
            threshold_height = np.std(abs_second_derivative)
            
            peaks, properties = find_peaks(abs_second_derivative, height=threshold_height)
            
            if verbose:
                print(f"\n=== DISCONTINUITY DETECTION (Window: {window_size}) ===")
                print(f"Second derivative std: {threshold_height:.4f}")
                print(f"Peak threshold: {threshold_height:.4f}")
                print(f"Peaks found at indices: {peaks}")
                print(f"Peak heights: {abs_second_derivative[peaks]}")
                print(f"Total discontinuities: {len(peaks)}")
            
            return len(peaks)
            
        except Exception as e:
            if verbose:
                print(f"Error in discontinuity detection: {e}")
            return float('inf')  # Return high number if filter fails
    
    def _apply_savgol_filter(self):
        """Apply Savitzky-Golay filter with individual window sizes and store results."""
        self.smoothed_data = {}
        self.polynomial_coeffs = {}
        
        print(f"\n{'='*50}")
        print(f"APPLYING SAVITZKY-GOLAY FILTER")
        print(f"{'='*50}")
        
        for col in self.target_cols:
            window_size = self.window_sizes[col]
            data = self.df[col].dropna()
            
            print(f"\n📊 Processing column: {col}")
            print(f"   Window size: {window_size}")
            print(f"   Data points: {len(data)}")
            
            if len(data) >= window_size:
                try:
                    smoothed = savgol_filter(data, window_size, self.poly_savgol)
                    self.smoothed_data[col] = smoothed
                    
                    # Store polynomial coefficients for the LAST window only
                    # This is used for EXTRAPOLATION beyond training data
                    # For interpolation within training data, coefficients are calculated on-demand
                    last_window_data = data.iloc[-window_size:].values
                    x_vals = np.arange(window_size)
                    coeffs = np.polyfit(x_vals, last_window_data, self.poly_savgol)
                    self.polynomial_coeffs[col] = coeffs
                    
                    print(f"   📊 Stored last-window coefficients: {coeffs[:3]}... (showing first 3)")
                    
                    # Also update the resampled data with smoothed values
                    self.df.loc[:len(smoothed)-1, col] = smoothed
                    
                    print(f"   ✓ Successfully applied Savitzky-Golay filter")
                    
                except Exception as e:
                    print(f"   ⚠ Warning: Could not apply Savitzky-Golay filter to {col}: {e}")
                    self.smoothed_data[col] = data.values
                    # Create simple linear coefficients as fallback
                    if len(data) >= 2:
                        slope = (data.iloc[-1] - data.iloc[-2])
                        self.polynomial_coeffs[col] = np.array([slope, data.iloc[-1]])
                    else:
                        self.polynomial_coeffs[col] = np.array([0, data.iloc[-1] if len(data) > 0 else 0])
            else:
                print(f"   ⚠ Warning: Not enough data points for {col} (need {window_size}, have {len(data)})")
                self.smoothed_data[col] = data.values
                if len(data) >= 2:
                    slope = (data.iloc[-1] - data.iloc[-2])
                    self.polynomial_coeffs[col] = np.array([slope, data.iloc[-1]])
                else:
                    self.polynomial_coeffs[col] = np.array([0, data.iloc[-1] if len(data) > 0 else 0])
    
    def interpolate(self, start_date, end_date, freq=None):
        """
        Interpolate values between start_date and end_date using Savitzky-Golay polynomial coefficients.
        
        COEFFICIENT SELECTION STRATEGY:
        - For dates WITHIN training range: Calculates coefficients from the appropriate local window
        - For dates BEYOND training range: Uses coefficients from the last window (extrapolation)
        - For missing values: Finds the best window that contains or is closest to the interpolation point
        
        Parameters:
        -----------
        start_date : str or datetime
            Start date for interpolation (string format like '2023-01-01')
        end_date : str or datetime
            End date for interpolation (string format)
        freq : str, optional
            Frequency string (e.g., 'D', 'H', '15T'). If None, uses detected frequency
            
        Returns:
        --------
        pandas.DataFrame
            DataFrame with interpolated values
        """
        start_date = pd.to_datetime(start_date)
        end_date = pd.to_datetime(end_date)
        
        # Use provided frequency or default to detected frequency
        if freq is None:
            freq_to_use = self.freq_str
        else:
            freq_to_use = freq
            
        # Generate date range
        date_range = pd.date_range(start=start_date, end=end_date, freq=freq_to_use)
        
        # Initialize result DataFrame
        result = pd.DataFrame({self.timestamp_col: date_range})
        
        # Get training data boundaries
        first_train_date = self.df[self.timestamp_col].iloc[0]
        last_train_date = self.df[self.timestamp_col].iloc[-1]
        
        print(f"\n🔮 Savitzky-Golay Interpolation Details:")
        print(f"Training data range: {first_train_date} to {last_train_date}")
        print(f"Interpolation range: {start_date} to {end_date}")
        print(f"Frequency: {freq_to_use}")
        
        for col in self.target_cols:
            window_size = self.window_sizes[col]
            data = self.df[col].dropna()
            timestamps = self.df[self.timestamp_col][:len(data)]
            
            predictions = []
            coeffs_info = []  # Track which coefficients were used
            
            for date in date_range:
                if date <= last_train_date:
                    # WITHIN/AT training range: Calculate appropriate window coefficients
                    coeffs, window_info = self._get_appropriate_coefficients(
                        col, date, data, timestamps, window_size)
                    coeffs_info.append(f"Window {window_info}")
                else:
                    # BEYOND training range: Use last window coefficients (extrapolation)
                    coeffs = self.polynomial_coeffs[col]
                    coeffs_info.append("Last window (extrapolation)")
                
                # Calculate prediction using selected coefficients
                if date <= last_train_date:
                    # For dates within training range, use position-based prediction
                    closest_idx = self._find_closest_timestamp_index(date, timestamps)
                    time_position = closest_idx % window_size  # Position within window
                    prediction = np.polyval(coeffs, time_position)
                else:
                    # For future dates, use time-based extrapolation
                    time_diff_seconds = (date - last_train_date).total_seconds()
                    freq_seconds = self.freq.total_seconds()
                    time_steps = time_diff_seconds / freq_seconds
                    prediction = np.polyval(coeffs, time_steps)
                    
                predictions.append(prediction)
                
            result[col] = predictions
            
            # Print coefficient usage summary
            unique_coeffs = list(set(coeffs_info))
            print(f"   {col}: Used {len(unique_coeffs)} different coefficient sets")
            for coeff_type in unique_coeffs[:3]:  # Show first 3 types
                count = coeffs_info.count(coeff_type)
                print(f"     {coeff_type}: {count} points")
            if len(unique_coeffs) > 3:
                print(f"     ... and {len(unique_coeffs)-3} more window types")
                
        return result
    
    def _get_appropriate_coefficients(self, col, target_date, data, timestamps, window_size):
        """
        Get appropriate Savitzky-Golay coefficients for a specific date within training range.
        
        Parameters:
        -----------
        col : str
            Column name
        target_date : pd.Timestamp
            Date for which to get coefficients
        data : pd.Series
            Data series for the column
        timestamps : pd.Series
            Corresponding timestamps
        window_size : int
            Window size for this column
            
        Returns:
        --------
        tuple : (coefficients, window_info_string)
        """
        # Find the closest timestamp index
        closest_idx = self._find_closest_timestamp_index(target_date, timestamps)
        
        # Determine the best window that includes or is close to this point
        data_len = len(data)
        
        # Try to center the window around the target point
        window_start = max(0, closest_idx - window_size // 2)
        window_end = min(data_len, window_start + window_size)
        
        # Adjust if window goes beyond data boundaries
        if window_end - window_start < window_size:
            if window_end == data_len:
                window_start = max(0, data_len - window_size)
            else:
                window_end = min(data_len, window_start + window_size)
        
        # Extract window data and fit polynomial
        window_data = data.iloc[window_start:window_end].values
        
        if len(window_data) >= window_size:
            x_vals = np.arange(len(window_data))
            coeffs = np.polyfit(x_vals, window_data, self.poly_savgol)
            window_info = f"[{window_start}:{window_end}]"
        else:
            # Fallback to last window coefficients if not enough data
            coeffs = self.polynomial_coeffs[col]
            window_info = "fallback"
            
        return coeffs, window_info
    
    def _find_closest_timestamp_index(self, target_date, timestamps):
        """Find the index of the closest timestamp to target_date."""
        time_diffs = np.abs(timestamps - target_date)
        return time_diffs.idxmin()
    
    def fit_tree_models(self, model='auto', tune=True, target_cols=None):
        """
        Fit tree models (Random Forest, XGBoost, or hybrid) to predict Savitzky-Golay output.
        
        Parameters:
        -----------
        model : str, default='auto'
            Model type: 'rf', 'xgb', 'hybrid', or 'auto'
            - 'auto': rf if rows < 10,000, else hybrid
        tune : bool, default=True
            Whether to perform hyperparameter tuning
        target_cols : list, optional
            Target columns to fit models for. If None, uses all target columns
            
        Returns:
        --------
        dict : Fitted models and feature importance for each target column
        """
        if target_cols is None:
            target_cols = self.target_cols
            
        # Determine model type
        n_rows = len(self.df)
        if model == 'auto':
            model = 'rf' if n_rows < 10000 else 'hybrid'
            
        if model in ['xgb', 'hybrid'] and not XGBOOST_AVAILABLE:
            print("⚠ XGBoost not available. Falling back to Random Forest.")
            model = 'rf'
            
        print(f"\n{'='*60}")
        print(f"FITTING TREE MODELS")
        print(f"{'='*60}")
        print(f"Model type: {model}")
        print(f"Data rows: {n_rows}")
        print(f"Hyperparameter tuning: {tune}")
        
        self.tree_models = {}
        self.feature_importance = {}
        
        for col in target_cols:
            print(f"\n🌳 Training model for column: {col}")
            print(f"{'='*40}")
            
            # Prepare features and target
            X, y = self._prepare_features(col)
            
            if len(X) == 0:
                print(f"⚠ No valid data for {col}. Skipping.")
                continue
                
            print(f"Training samples: {len(X)}")
            print(f"Features: {X.columns.tolist()}")
            
            # Train model(s)
            if model == 'rf':
                model_obj = self._train_random_forest(X, y, tune)
                self.tree_models[col] = {'rf': model_obj}
                
            elif model == 'xgb':
                model_obj = self._train_xgboost(X, y, tune)
                self.tree_models[col] = {'xgb': model_obj}
                
            elif model == 'hybrid':
                rf_model = self._train_random_forest(X, y, tune)
                xgb_model = self._train_xgboost(X, y, tune)
                self.tree_models[col] = {'rf': rf_model, 'xgb': xgb_model}
                
            # Store feature importance
            self._calculate_feature_importance(col, X.columns)
            
        print(f"\n✅ Tree model training completed for {len(self.tree_models)} columns")
        return self.tree_models
    
    def _prepare_features(self, target_col):
        """Prepare features for tree model training."""
        # Get Savitzky-Golay smoothed data as target
        if target_col not in self.smoothed_data:
            return pd.DataFrame(), pd.Series()
            
        y = pd.Series(self.smoothed_data[target_col])
        n = len(y)
        
        # Create base DataFrame
        df_base = pd.DataFrame({'y': y})
        
        # Feature engineering - 6 pruned causal features
        df_feat = df_base.copy()
        df_feat['ema_5']        = df_feat['y'].ewm(span=5,  adjust=False).mean().shift(1)
        df_feat['ema_10']       = df_feat['y'].ewm(span=10, adjust=False).mean().shift(1)
        df_feat['roll_mean_5']  = df_feat['y'].rolling(5,  min_periods=1).mean().shift(1)
        df_feat['roll_mean_21'] = df_feat['y'].rolling(21, min_periods=1).mean().shift(1)
        df_feat['diff_1']       = df_feat['y'] - df_feat['y'].shift(1)
        df_feat['t_norm']       = df_feat.index / n
        
        # Select features in order of importance
        features = ['ema_10', 't_norm', 'roll_mean_5', 'roll_mean_21', 'ema_5', 'diff_1']
        
        X = df_feat[features]
        y = df_feat['y']
        
        # Remove rows with NaN (due to shifts and rolling windows)
        valid_mask = X.notna().all(axis=1) & y.notna()
        X = X[valid_mask]
        y = y[valid_mask]
        
        return X, y
    
    def _train_random_forest(self, X, y, tune):
        """Train Random Forest model with optional hyperparameter tuning."""
        if tune:
            print("🔍 Hyperparameter tuning Random Forest...")
            
            param_grid = {
                'n_estimators': [100, 200, 400, 500],
                'max_depth': [3, 5, 7, 10]
            }
            
            rf = RandomForestRegressor(random_state=42)
            
            # Use TimeSeriesSplit for time series data
            tscv = TimeSeriesSplit(n_splits=5)
            
            grid_search = GridSearchCV(
                rf, param_grid, 
                cv=tscv, 
                scoring='neg_mean_squared_error',
                n_jobs=-1,
                verbose=0
            )
            
            grid_search.fit(X, y)
            
            best_params = grid_search.best_params_
            best_score = np.sqrt(-grid_search.best_score_)
            best_score_pct = (best_score / y.mean()) * 100
            
            print(f"   Best params: {best_params}")
            print(f"   Best RMSE: {best_score:.4f} ({best_score_pct:.2f}% of mean)")
            
            # Fit final model on all data
            final_model = RandomForestRegressor(**best_params, random_state=42)
            
        else:
            print("🌲 Using default Random Forest parameters...")
            final_model = RandomForestRegressor(n_estimators=200, max_depth=7, random_state=42)
            
        final_model.fit(X, y)
        
        # Calculate final RMSE
        y_pred = final_model.predict(X)
        rmse = np.sqrt(mean_squared_error(y, y_pred))
        rmse_pct = (rmse / y.mean()) * 100
        print(f"   Final training RMSE: {rmse:.4f} ({rmse_pct:.2f}% of mean)")
        
        return final_model
    
    def _train_xgboost(self, X, y, tune):
        """Train XGBoost model with optional hyperparameter tuning."""
        if tune:
            print("🔍 Hyperparameter tuning XGBoost...")
            
            param_grid = {
                'n_estimators': [100, 200, 400, 500],
                'max_depth': [3, 5, 7, 10]
            }
            
            xgb = XGBRegressor(random_state=42, verbosity=0)
            
            # Use TimeSeriesSplit for time series data
            tscv = TimeSeriesSplit(n_splits=5)
            
            grid_search = GridSearchCV(
                xgb, param_grid, 
                cv=tscv, 
                scoring='neg_mean_squared_error',
                n_jobs=-1,
                verbose=0
            )
            
            grid_search.fit(X, y)
            
            best_params = grid_search.best_params_
            best_score = np.sqrt(-grid_search.best_score_)
            best_score_pct = (best_score / y.mean()) * 100
            
            print(f"   Best params: {best_params}")
            print(f"   Best RMSE: {best_score:.4f} ({best_score_pct:.2f}% of mean)")
            
            # Fit final model on all data
            final_model = XGBRegressor(**best_params, random_state=42, verbosity=0)
            
        else:
            print("🚀 Using default XGBoost parameters...")
            final_model = XGBRegressor(n_estimators=200, max_depth=7, random_state=42, verbosity=0)
            
        final_model.fit(X, y)
        
        # Calculate final RMSE
        y_pred = final_model.predict(X)
        rmse = np.sqrt(mean_squared_error(y, y_pred))
        rmse_pct = (rmse / y.mean()) * 100
        print(f"   Final training RMSE: {rmse:.4f} ({rmse_pct:.2f}% of mean)")
        
        return final_model
    
    def _calculate_feature_importance(self, col, feature_names):
        """Calculate and store feature importance."""
        if col not in self.tree_models:
            return
            
        importance_dict = {}
        
        if 'rf' in self.tree_models[col]:
            rf_importance = self.tree_models[col]['rf'].feature_importances_
            importance_dict['rf'] = dict(zip(feature_names, rf_importance))
            
        if 'xgb' in self.tree_models[col]:
            xgb_importance = self.tree_models[col]['xgb'].feature_importances_
            importance_dict['xgb'] = dict(zip(feature_names, xgb_importance))
            
        # Calculate hybrid importance if both models exist
        if 'rf' in importance_dict and 'xgb' in importance_dict:
            hybrid_importance = {}
            for feature in feature_names:
                hybrid_importance[feature] = 0.5 * importance_dict['rf'][feature] + 0.5 * importance_dict['xgb'][feature]
            importance_dict['hybrid'] = hybrid_importance
            
        self.feature_importance[col] = importance_dict
        
        # Print feature importance
        if 'hybrid' in importance_dict:
            importance_to_show = importance_dict['hybrid']
            model_type = "Hybrid"
        elif 'rf' in importance_dict:
            importance_to_show = importance_dict['rf']
            model_type = "Random Forest"
        else:
            importance_to_show = importance_dict['xgb']
            model_type = "XGBoost"
            
        print(f"   {model_type} Feature Importance:")
        sorted_importance = sorted(importance_to_show.items(), key=lambda x: x[1], reverse=True)
        for feature, importance in sorted_importance:
            print(f"     {feature}: {importance:.4f}")
    
    def predict_tree(self, start_date, end_date, freq=None, target_cols=None):
        """
        Predict using tree models for dates after the last Savitzky-Golay datapoint.
        
        Parameters:
        -----------
        start_date : str or datetime
            Start date for prediction (string format like '2023-01-01')
        end_date : str or datetime  
            End date for prediction (string format)
        freq : str, optional
            Frequency string (e.g., 'D', 'H', '15T'). If None, uses detected frequency
        target_cols : list, optional
            Target columns to predict. If None, uses all target columns with fitted models
            
        Returns:
        --------
        pandas.DataFrame
            DataFrame with tree model predictions
        """
        if not hasattr(self, 'tree_models') or not self.tree_models:
            raise ValueError("No tree models have been fitted. Call fit_tree_models() first.")
            
        start_date = pd.to_datetime(start_date)
        end_date = pd.to_datetime(end_date)
        
        # Get last datapoint timestamp
        last_train_date = self.df[self.timestamp_col].iloc[-1]
        
        # Check if start_date is after last training point
        if start_date <= last_train_date:
            print(f"⚠ Warning: Start date {start_date} is not after last training datapoint {last_train_date}")
            print(f"📊 Calling interpolate function for this date range instead...")
            return self.interpolate(start_date, end_date, freq)
            
        if target_cols is None:
            target_cols = list(self.tree_models.keys())
            
        # Use provided frequency or default to detected frequency
        if freq is None:
            freq_to_use = self.freq_str
        else:
            freq_to_use = freq
            
        # Generate prediction date range
        date_range = pd.date_range(start=start_date, end=end_date, freq=freq_to_use)
        
        # Initialize result DataFrame
        result = pd.DataFrame({self.timestamp_col: date_range})
        
        print(f"\n🔮 Making tree model predictions...")
        print(f"Prediction period: {start_date} to {end_date}")
        print(f"Frequency: {freq_to_use}")
        print(f"Prediction points: {len(date_range)}")
        
        for col in target_cols:
            if col not in self.tree_models:
                print(f"⚠ No model found for {col}. Skipping.")
                continue
                
            print(f"📈 Predicting {col}...")
            
            # Prepare features for prediction
            predictions = self._predict_with_tree_model(col, date_range, last_train_date)
            result[col] = predictions
            
        return result
    
    def _predict_with_tree_model(self, col, date_range, last_train_date):
        """Generate predictions using the tree model for a specific column."""
        models = self.tree_models[col]
        
        # Get the last known values for feature calculation
        last_y_values = self.smoothed_data[col][-50:]  # Use last 50 points for feature calculation
        
        predictions = []
        current_values = list(last_y_values)  # Start with historical values
        
        for i, date in enumerate(date_range):
            # Calculate features based on current values
            if len(current_values) >= 21:  # Need at least 21 values for roll_mean_21
                y_series = pd.Series(current_values)
                n_total = len(self.smoothed_data[col]) + i + 1  # Total length including prediction
                
                # Calculate features (same as training)
                features = {
                    'ema_10': y_series.ewm(span=10, adjust=False).mean().iloc[-1],
                    't_norm': n_total / (len(self.smoothed_data[col]) + len(date_range)),
                    'roll_mean_5': y_series.rolling(5, min_periods=1).mean().iloc[-1],
                    'roll_mean_21': y_series.rolling(21, min_periods=1).mean().iloc[-1],
                    'ema_5': y_series.ewm(span=5, adjust=False).mean().iloc[-1],
                    'diff_1': y_series.iloc[-1] - y_series.iloc[-2] if len(y_series) > 1 else 0
                }
                
                # Create feature vector
                feature_order = ['ema_10', 't_norm', 'roll_mean_5', 'roll_mean_21', 'ema_5', 'diff_1']
                X_pred = pd.DataFrame([features])[feature_order]
                
                # Make prediction
                if 'rf' in models and 'xgb' in models:
                    # Hybrid prediction
                    rf_pred = models['rf'].predict(X_pred)[0]
                    xgb_pred = models['xgb'].predict(X_pred)[0]
                    prediction = 0.5 * rf_pred + 0.5 * xgb_pred
                elif 'rf' in models:
                    prediction = models['rf'].predict(X_pred)[0]
                else:
                    prediction = models['xgb'].predict(X_pred)[0]
                    
            else:
                # Not enough historical data, use simple extrapolation
                if len(current_values) >= 2:
                    prediction = current_values[-1] + (current_values[-1] - current_values[-2])
                else:
                    prediction = current_values[-1] if current_values else 0
                    
            predictions.append(prediction)
            current_values.append(prediction)  # Add prediction to history for next iteration
            
            # Keep only recent values to avoid memory issues
            if len(current_values) > 100:
                current_values = current_values[-50:]
                
        return predictions
    
    def plot(self, figsize=(12, 8), show_original=True, save_fig=True):
        """
        Plot the original data and Savitzky-Golay smoothed data.
        Creates separate figures for each target column.
        
        Parameters:
        -----------
        figsize : tuple, default=(12, 8)
            Figure size for each plot
        show_original : bool, default=True
            Whether to show original unprocessed data points
        save_fig : bool, default=True
            Whether to save the figures to disk
        """
        
        for col in self.target_cols:
            # Create separate figure for each column
            fig, ax = plt.subplots(1, 1, figsize=figsize)
            window_size = self.window_sizes[col]
            
            # Plot original data if requested
            if show_original and hasattr(self, 'df_original'):
                ax.plot(self.df_original[self.timestamp_col], self.df_original[col], 
                       'o', alpha=0.4, label=f'Original {col}', markersize=3, color='lightgray')
            
            # Plot resampled raw data
            ax.plot(self.df[self.timestamp_col], self.df[col], 
                   'o-', alpha=0.7, label=f'Resampled {col}', markersize=4)
            
            # Plot smoothed data if available
            if col in self.smoothed_data:
                ax.plot(self.df[self.timestamp_col][:len(self.smoothed_data[col])], 
                       self.smoothed_data[col], 
                       '-', linewidth=3, label=f'Savitzky-Golay {col}', alpha=0.8)
            
            ax.set_ylabel(col)
            ax.set_xlabel('Time')
            ax.grid(True, alpha=0.3)
            ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            
            plt.title(f'Savitzky-Golay Smoothing: {col} (Window: {window_size}, Poly: {self.poly_savgol}, Freq: {self.freq_str})')
            plt.tight_layout()
            
            # Save figure if requested
            if save_fig:
                # Clean column name for filename (remove special characters)
                col_name_clean = "".join(c for c in col if c.isalnum() or c in ('_', '-')).rstrip()
                filename = f"savgol_plot_{col_name_clean}_window{window_size}_poly{self.poly_savgol}.png"
                plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
                print(f"Plot saved as: {filename}")
            
            plt.show()
            
        print(f"\nGenerated {len(self.target_cols)} separate plots for each target column.")
    
    def analyze_discontinuities(self, target_col=None, show_plot=True, save_fig=True):
        """
        Analyze and visualize discontinuities in the data.
        
        Parameters:
        -----------
        target_col : str, optional
            Target column to analyze. If None, uses first target column.
        show_plot : bool, default=True
            Whether to show visualization of discontinuity detection
        save_fig : bool, default=True
            Whether to save the discontinuity analysis figure to disk
            
        Returns:
        --------
        dict : Analysis results including discontinuity locations and statistics
        """
        if target_col is None:
            target_col = self.target_cols[0]
            
        # Get the window size for this specific column
        window_size = self.window_sizes[target_col]
        data = self.df[target_col].dropna().values
        
        print(f"\n=== DISCONTINUITY ANALYSIS: {target_col} ===")
        print(f"Using optimized window size: {window_size}")
        
        # Get detailed discontinuity info with this column's window size
        change_points = self._calculate_change_points(data, window_size, verbose=True)
        
        # Apply smoothing for visualization
        smoothed = savgol_filter(data, window_size, self.poly_savgol)
        first_derivative = np.gradient(smoothed)
        second_derivative = np.gradient(first_derivative)
        abs_second_derivative = np.abs(second_derivative)
        
        # Find discontinuity locations
        threshold_height = np.std(abs_second_derivative)
        peaks, properties = find_peaks(abs_second_derivative, height=threshold_height)
        
        # Convert indices to timestamps if available
        timestamps = self.df[self.timestamp_col][:len(data)]
        discontinuity_times = timestamps.iloc[peaks] if len(peaks) > 0 else []
        
        results = {
            'target_column': target_col,
            'total_discontinuities': len(peaks),
            'discontinuity_indices': peaks,
            'discontinuity_times': discontinuity_times,
            'threshold_used': threshold_height,
            'window_size': window_size,
            'second_derivative_std': threshold_height
        }
        
        if show_plot:
            fig, axes = plt.subplots(4, 1, figsize=(12, 12), sharex=True)
            
            # Plot 1: Original vs Smoothed data
            axes[0].plot(timestamps, data, 'o-', alpha=0.6, label='Original', markersize=3)
            axes[0].plot(timestamps[:len(smoothed)], smoothed, '-', linewidth=2, label='Savitzky-Golay')
            axes[0].set_ylabel('Value')
            axes[0].set_title(f'Original vs Smoothed Data: {target_col}')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            
            # Plot 2: First Derivative
            axes[1].plot(timestamps[:len(first_derivative)], first_derivative, 'g-', linewidth=2)
            axes[1].set_ylabel('1st Derivative')
            axes[1].set_title('First Derivative (Rate of Change)')
            axes[1].grid(True, alpha=0.3)
            
            # Plot 3: Second Derivative with peaks marked
            axes[2].plot(timestamps[:len(second_derivative)], second_derivative, 'b-', linewidth=2, label='2nd Derivative')
            axes[2].plot(timestamps[:len(abs_second_derivative)], abs_second_derivative, 'r-', linewidth=2, label='|2nd Derivative|')
            axes[2].axhline(y=threshold_height, color='orange', linestyle='--', label=f'Threshold ({threshold_height:.4f})')
            if len(peaks) > 0:
                axes[2].plot(timestamps.iloc[peaks], abs_second_derivative[peaks], 'ro', markersize=8, label='Discontinuities')
            axes[2].set_ylabel('2nd Derivative')
            axes[2].set_title('Second Derivative (Discontinuity Detection)')
            axes[2].legend()
            axes[2].grid(True, alpha=0.3)
            
            # Plot 4: Discontinuity markers on original data
            axes[3].plot(timestamps, data, 'o-', alpha=0.6, markersize=3)
            if len(peaks) > 0:
                axes[3].scatter(timestamps.iloc[peaks], data[peaks], color='red', s=100, zorder=5, 
                              label=f'{len(peaks)} Discontinuities', marker='X')
            axes[3].set_ylabel('Value')
            axes[3].set_xlabel('Time')
            axes[3].set_title('Discontinuities Marked on Original Data')
            axes[3].legend()
            axes[3].grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            # Save figure if requested
            if save_fig:
                # Clean column name for filename (remove special characters)
                col_name_clean = "".join(c for c in target_col if c.isalnum() or c in ('_', '-')).rstrip()
                filename = f"discontinuity_analysis_{col_name_clean}_window{window_size}_poly{self.poly_savgol}.png"
                plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
                print(f"Discontinuity analysis plot saved as: {filename}")
            
            plt.show()
        
        print(f"\nSUMMARY:")
        print(f"Target column: {target_col}")
        print(f"Total discontinuities found: {len(peaks)}")
        print(f"Discontinuity threshold: {threshold_height:.4f}")
        print(f"Window size used: {window_size}")
        if len(peaks) > 0:
            print(f"Discontinuity times: {list(discontinuity_times)}")
        
        return results
    
    def _create_forecast_plot(self, col, interp_forecast, tree_forecast, 
                            forecast_start, forecast_end, save_fig=True, 
                            show_interpolation=True, show_tree=True):
        """
        Create detailed forecast plot for a specific column.
        
        Parameters:
        -----------
        col : str
            Target column name
        interp_forecast : DataFrame
            Interpolation forecast results
        tree_forecast : DataFrame  
            Tree model forecast results
        forecast_start : str
            Start date of forecast
        forecast_end : str
            End date of forecast
        save_fig : bool, default=True
            Whether to save the figure
        show_interpolation : bool, default=True
            Whether to display interpolation forecast
        show_tree : bool, default=True
            Whether to display tree model forecast
        """
        
        # Get historical data (last 30 days for context)
        hist_data = self.df.copy()
        cutoff_date = pd.to_datetime(forecast_start) - pd.Timedelta(days=30)
        hist_data = hist_data[hist_data[self.timestamp_col] >= cutoff_date]
        
        # Create figure
        fig, ax = plt.subplots(1, 1, figsize=(15, 8))
        
        # Plot historical data
        ax.plot(hist_data[self.timestamp_col], hist_data[col], 
               'o-', alpha=0.6, color='blue', label=f'Historical {col}', markersize=4)
        
        # Plot Savitzky-Golay smoothed historical data
        if col in self.smoothed_data:
            smoothed_len = len(self.smoothed_data[col])
            hist_timestamps = self.df[self.timestamp_col][:smoothed_len]
            recent_mask = hist_timestamps >= cutoff_date
            
            ax.plot(hist_timestamps[recent_mask], 
                   self.smoothed_data[col][recent_mask], 
                   '-', linewidth=3, color='darkblue', alpha=0.8,
                   label=f'Savitzky-Golay {col}')
        
        # Plot interpolation forecast (optional)
        if show_interpolation:
            ax.plot(interp_forecast[self.timestamp_col], interp_forecast[col], 
                   's-', color='green', linewidth=2, markersize=6,
                   label=f'Interpolation Forecast', alpha=0.8)
        
        # Plot tree model forecast (optional)
        if show_tree and col in tree_forecast.columns:
            ax.plot(tree_forecast[self.timestamp_col], tree_forecast[col], 
                   '^-', color='red', linewidth=2, markersize=6,
                   label=f'Tree Model Forecast', alpha=0.8)
        
        # Add vertical line at forecast start
        ax.axvline(x=pd.to_datetime(forecast_start), color='orange', 
                  linestyle='--', alpha=0.7, label='Forecast Start')
        
        # Formatting
        forecast_methods = []
        if show_interpolation: forecast_methods.append("Interpolation")
        if show_tree and col in tree_forecast.columns: forecast_methods.append("Tree Model")
        methods_str = " vs ".join(forecast_methods) if len(forecast_methods) > 1 else forecast_methods[0] if forecast_methods else "No Forecast"
        
        ax.set_title(f'1-Week Forecast: {col} ({methods_str})\n({forecast_start} to {forecast_end})', 
                    fontsize=14, fontweight='bold')
        ax.set_xlabel('Time', fontsize=12)
        ax.set_ylabel(col, fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        # Add forecast statistics box
        if show_interpolation or (show_tree and col in tree_forecast.columns):
            stats_text = f'Forecast Statistics:\n'
            
            if show_interpolation:
                interp_mean = interp_forecast[col].mean()
                interp_std = interp_forecast[col].std()
                stats_text += f'Interpolation: μ={interp_mean:.2f}, σ={interp_std:.2f}\n'
            
            if show_tree and col in tree_forecast.columns:
                tree_mean = tree_forecast[col].mean()
                tree_std = tree_forecast[col].std()
                stats_text += f'Tree Model: μ={tree_mean:.2f}, σ={tree_std:.2f}'
            
            ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, 
                   verticalalignment='top', bbox=dict(boxstyle='round', 
                   facecolor='lightgray', alpha=0.8), fontsize=10)
        
        plt.tight_layout()
        
        # Save figure
        if save_fig:
            col_name_clean = "".join(c for c in col if c.isalnum() or c in ('_', '-')).rstrip()
            method_suffix = ""
            if show_interpolation and show_tree:
                method_suffix = "_both"
            elif show_interpolation:
                method_suffix = "_interp"
            elif show_tree:
                method_suffix = "_tree"
            filename = f"forecast_1week_{col_name_clean}{method_suffix}.png"
            plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"📊 Forecast plot saved as: {filename}")
        
        plt.show()
    
    def _create_forecast_comparison_plot(self, interp_forecast, tree_forecast, 
                                       forecast_start, forecast_end, save_fig=True):
        """Create summary comparison plot for all target columns."""
        
        n_cols = len(self.target_cols)
        fig, axes = plt.subplots(n_cols, 1, figsize=(14, 4*n_cols), sharex=True)
        
        if n_cols == 1:
            axes = [axes]
        
        for i, col in enumerate(self.target_cols):
            ax = axes[i]
            
            # Plot both forecasts
            ax.plot(interp_forecast[self.timestamp_col], interp_forecast[col], 
                   's-', color='green', linewidth=2, markersize=6,
                   label=f'Interpolation', alpha=0.8)
            
            if col in tree_forecast.columns:
                ax.plot(tree_forecast[self.timestamp_col], tree_forecast[col], 
                       '^-', color='red', linewidth=2, markersize=6,
                       label=f'Tree Model', alpha=0.8)
                
                # Calculate and display difference
                diff = np.abs(interp_forecast[col] - tree_forecast[col])
                mean_diff = diff.mean()
                max_diff = diff.max()
                
                ax.text(0.98, 0.95, f'MAE: {mean_diff:.3f}\nMax Diff: {max_diff:.3f}', 
                       transform=ax.transAxes, verticalalignment='top',
                       horizontalalignment='right',
                       bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8),
                       fontsize=9)
            
            ax.set_ylabel(col, fontsize=11)
            ax.grid(True, alpha=0.3)
            ax.legend(loc='upper left')
            ax.set_title(f'{col} - Method Comparison', fontsize=12)
        
        axes[-1].set_xlabel('Time', fontsize=12)
        plt.suptitle(f'1-Week Forecast Comparison\n({forecast_start} to {forecast_end})', 
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        # Save figure
        if save_fig:
            filename = f"forecast_comparison_1week_all_columns.png"
            plt.savefig(filename, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"📊 Forecast comparison plot saved as: {filename}")
        
        plt.show()

# ======================================================================
# COMPLETE DEMO WITH ATM DATA
# ======================================================================

if __name__ == "__main__":
    print("🚀 SavGolProphet Complete Demo with ATM Data")
    print("="*60)
    
    try:
        # Read the ATM data
        df = pd.read_csv(os.getcwd() + '/atm_data2.csv', skiprows=3)
        print("✅ ATM data loaded successfully!")
        print(f"📊 Data shape: {df.shape}")
        print("\n📋 Column names:")
        print(df.columns.tolist())
        print("\n👀 First few rows:")
        print(df.head())
        
        print("\n" + "="*60)
        print("🔧 INITIALIZING SAVGOL PROPHET")
        print("="*60)
        
        # Initialize SavGolProphet (automatically optimizes everything)
        prophet = SavGolProphet(df)
        
        print("\n" + "="*60)
        print("📊 VISUALIZING RESULTS")
        print("="*60)
        
        # Plot the Savitzky-Golay smoothing results
        prophet.plot()
        
        # Analyze discontinuities for the first target column
        print("\n" + "="*60)
        print("🔍 DISCONTINUITY ANALYSIS")
        print("="*60)
        
        discontinuity_results = prophet.analyze_discontinuities()
        
        print("\n" + "="*60)
        print("🔮 INTERPOLATION EXAMPLES")
        print("="*60)
        
        # Get date range for interpolation
        last_date = prophet.df[prophet.timestamp_col].iloc[-1]
        start_interp = (last_date + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
        end_interp = (last_date + pd.Timedelta(days=7)).strftime('%Y-%m-%d')
        
        # 1. Interpolate with original frequency
        print(f"\n1. Future interpolation from {start_interp} to {end_interp}:")
        future_data_orig = prophet.interpolate(start_interp, end_interp)
        print(future_data_orig.head())
        
        # 2. Interpolate with hourly frequency
        print(f"\n2. Hourly interpolation:")
        future_data_hourly = prophet.interpolate(start_interp, end_interp, freq='H')
        print(f"Generated {len(future_data_hourly)} hourly predictions")
        print(future_data_hourly.head())
        
        # 3. Demonstrate interpolation for missing values within training range
        print(f"\n3. Missing value interpolation (within training range):")
        within_range_start = prophet.df[prophet.timestamp_col].iloc[10].strftime('%Y-%m-%d')
        within_range_end = prophet.df[prophet.timestamp_col].iloc[20].strftime('%Y-%m-%d') 
        missing_interp = prophet.interpolate(within_range_start, within_range_end, freq='H')
        print(f"Interpolated missing values from {within_range_start} to {within_range_end}")
        print(f"This uses APPROPRIATE WINDOW coefficients (not just last window)")
        print(missing_interp.head())
        
        print("\n" + "="*60)
        print("🌳 TREE MODEL TRAINING & PREDICTION")
        print("="*60)
        
        # Fit tree models with hyperparameter tuning
        print("\n🌳 Training tree models...")
        models = prophet.fit_tree_models(model='auto', tune=True)
        
        # Tree model predictions (only for dates after last training point)
        print(f"\n🔮 Tree model predictions from {start_interp} to {end_interp}:")
        tree_predictions = prophet.predict_tree(start_interp, end_interp)
        print(tree_predictions.head())
        
        # Compare interpolation vs tree predictions
        print(f"\n📊 Method comparison (first 5 predictions):")
        comparison = pd.merge(future_data_orig, tree_predictions, 
                            on=prophet.timestamp_col, suffixes=('_interpolation', '_tree'))
        print(comparison.head())
        
        print("\n" + "="*60)
        print("📈 1-WEEK FORECASTING DEMO")
        print("="*60)
        
        # Create 1-week forecast starting from last data point
        forecast_start = (last_date + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
        forecast_end = (last_date + pd.Timedelta(days=7)).strftime('%Y-%m-%d')
        
        print(f"📈 Creating 1-week forecast from {forecast_start} to {forecast_end}")
        
        # Generate predictions with both methods
        interp_forecast = prophet.interpolate(forecast_start, forecast_end, freq='H')
        tree_forecast = prophet.predict_tree(forecast_start, forecast_end, freq='H')
        
        print(f"📊 Interpolation uses LAST WINDOW coefficients (extrapolation beyond training)")
        print(f"🌳 Tree models use FEATURE-BASED recursive prediction")
        print(f"📈 Both methods now predicting {len(interp_forecast)} daily points")
        
        # Create comprehensive forecast visualization for each target column
        for col in prophet.target_cols:
            # Show both methods comparison (default)
            prophet._create_forecast_plot(col, interp_forecast, tree_forecast, 
                                        forecast_start, forecast_end, save_fig=True,
                                        show_interpolation=True, show_tree=True)
        
        # Create summary comparison plot
        prophet._create_forecast_comparison_plot(interp_forecast, tree_forecast, 
                                               forecast_start, forecast_end, save_fig=True)
        
        print(f"\n✅ COMPLETE DEMO FINISHED!")
        
    except Exception as e:
        print(f"❌ Error: {e}")