"""
PPE Data Loader Module

This module provides functions for loading and preprocessing the Perturbed Parameter Ensemble (PPE) 
climate model data, including handling variable-length time series and managing ensemble members.
"""

import xarray as xr
import numpy as np
import pandas as pd
from pathlib import Path


def load_ensemble_variable(var_name, component, base_dir, max_members=None):
    """
    Load a variable from all ensemble members into a single xarray Dataset.
    Handles cases where ensemble members have different time lengths by padding with NaN.
    
    Parameters:
    -----------
    var_name : str
        Variable name (e.g., 'TREFHT', 'fgco2')
    component : str
        Component name (e.g., 'atm', 'ocn', 'lnd')
    base_dir : Path or str
        Base directory containing ensemble_member.XXX folders
    max_members : int, optional
        Maximum number of ensemble members to load
    
    Returns:
    --------
    xr.Dataset with added 'ensemble' dimension, or None if loading fails
    """
    ensemble_dirs = sorted(Path(base_dir).glob('ensemble_member.*'))
    if max_members:
        ensemble_dirs = ensemble_dirs[:max_members]
    
    datasets = []
    member_ids = []
    
    for ens_dir in ensemble_dirs:
        # Construct filename pattern
        pattern = f"{var_name}_{component}_ensemble_member.*_preproc.nc"
        files = list(ens_dir.glob(pattern))
        
        if files:
            try:
                ds = xr.open_dataset(files[0])
                member_id = int(ens_dir.name.split('.')[-1])
                datasets.append(ds)
                member_ids.append(member_id)
            except Exception as e:
                print(f"Error loading {files[0]}: {e}")
    
    if datasets:
        # Find the maximum time dimension size
        max_time = max(ds.sizes.get('time', 0) for ds in datasets)
        
        # Pad all datasets to have the same time dimension
        aligned_datasets = []
        for ds in datasets:
            if 'time' in ds.sizes and ds.sizes['time'] < max_time:
                # Pad with NaN to match max_time
                pad_width = max_time - ds.sizes['time']
                ds = ds.pad(time=(0, pad_width), constant_values=np.nan)
            # Reset time coordinate to simple integer index to avoid duplicate issues
            if 'time' in ds.sizes:
                ds = ds.assign_coords(time=range(ds.sizes['time']))
            aligned_datasets.append(ds)
        
        # Concatenate along new ensemble dimension
        combined = xr.concat(aligned_datasets, dim='ensemble')
        combined = combined.assign_coords(ensemble=member_ids)
        return combined
    else:
        return None


class PPEEnsemble:
    """
    Perturbed Parameter Ensemble (PPE) data manager.
    
    Provides methods to scan available variables and load them efficiently.
    """
    
    def __init__(self, base_dir, params_file=None, drop_correlated=True):
        """
        Initialize the PPE ensemble manager.
        
        Parameters:
        -----------
        base_dir : Path or str
            Base directory containing ensemble_member.XXX folders
        params_file : str or Path, optional
            Path to the parameters CSV file. If provided, parameters will be loaded.
        drop_correlated : bool, default=True
            Whether to drop parameters that are correlated with d_max
        """
        self.base_dir = Path(base_dir)
        self.ensemble_dirs = sorted(self.base_dir.glob('ensemble_member.*'))
        self.n_members = len(self.ensemble_dirs)
        self._variables_cache = None
        self.params_df = None
        
        # Load parameters if file path is provided
        if params_file is not None:
            self.params_df = load_parameters(params_file, drop_correlated=drop_correlated)
            print(f"Loaded parameters: {self.params_df.shape[0]} members, {self.params_df.shape[1]} parameters")
        
    def scan_variables(self):
        """
        Scan all variables available in the ensemble.
        
        Returns:
        --------
        dict : Dictionary of {component: [var_names]} for all available variables
        """
        if self._variables_cache is not None:
            return self._variables_cache
            
        var_dict = {}
        sample_dir = self.ensemble_dirs[0]
        
        for nc_file in sample_dir.glob('*.nc'):
            parts = nc_file.stem.replace('_preproc', '').split('_')
            var_name = parts[0]
            component = parts[1] if len(parts) > 2 else 'unknown'
            
            if component not in var_dict:
                var_dict[component] = []
            var_dict[component].append(var_name)
        
        self._variables_cache = {k: sorted(v) for k, v in var_dict.items()}
        return self._variables_cache
    
    def load_variable(self, var_name, component, max_members=None):
        """
        Load a variable across ensemble members.
        
        Parameters:
        -----------
        var_name : str
            Variable name
        component : str
            Component name
        max_members : int, optional
            Maximum number of ensemble members to load
            
        Returns:
        --------
        xr.Dataset with ensemble dimension
        """
        return load_ensemble_variable(var_name, component, self.base_dir, max_members)
    
    def load_multiple_variables(self, var_list, max_members=None):
        """
        Load multiple variables into a dictionary.
        
        Parameters:
        -----------
        var_list : list of tuples
            List of (var_name, component) tuples
        max_members : int, optional
            Maximum number of ensemble members
            
        Returns:
        --------
        dict : Dictionary of {var_name: xr.Dataset}
        """
        datasets = {}
        for var_name, component in var_list:
            print(f"Loading {var_name} ({component})...")
            ds = self.load_variable(var_name, component, max_members)
            if ds is not None:
                datasets[var_name] = ds
        return datasets
    
    def get_parameter_matrix(self, member_ids=None, exclude_columns=None):
        """
        Get the parameter matrix for specified ensemble members.
        
        Parameters:
        -----------
        member_ids : array-like, optional
            List of ensemble member IDs to include. If None, all members are returned.
        exclude_columns : list of str, optional
            Columns to exclude from the parameter matrix (e.g., ['nmb_sim', 'is_complete'])
            
        Returns:
        --------
        pd.DataFrame : Parameter matrix with selected members and columns
        """
        if self.params_df is None:
            raise ValueError("Parameters not loaded. Provide params_file when initializing PPEEnsemble.")
        
        # Filter by member IDs if specified
        if member_ids is not None:
            params = self.params_df[self.params_df['nmb_sim'].isin(member_ids)].copy()
        else:
            params = self.params_df.copy()
        
        # Exclude specified columns
        if exclude_columns is None:
            exclude_columns = ['nmb_sim']
        
        # Remove any columns that should be excluded
        cols_to_drop = [col for col in exclude_columns if col in params.columns]
        if cols_to_drop:
            params = params.drop(columns=cols_to_drop)
        
        return params
    
    def get_parameter_ranges(self):
        """
        Get the range (min, max) for each parameter.
        
        Returns:
        --------
        pd.DataFrame : DataFrame with columns ['parameter', 'min', 'max', 'range']
        """
        if self.params_df is None:
            raise ValueError("Parameters not loaded. Provide params_file when initializing PPEEnsemble.")
        
        # Exclude non-parameter columns
        param_cols = [col for col in self.params_df.columns 
                     if col not in ['nmb_sim', 'is_complete']]
        
        ranges = []
        for col in param_cols:
            ranges.append({
                'parameter': col,
                'min': self.params_df[col].min(),
                'max': self.params_df[col].max(),
                'range': self.params_df[col].max() - self.params_df[col].min()
            })
        
        return pd.DataFrame(ranges)
    
    def __repr__(self):
        params_info = f", {self.params_df.shape[1]} params" if self.params_df is not None else ""
        return f"PPEEnsemble({self.n_members} members{params_info}, path={self.base_dir})"


def load_parameters(csv_path, drop_correlated=True):
    """
    Load PPE parameters from CSV file.
    
    Parameters:
    -----------
    csv_path : str or Path
        Path to the parameters CSV file
    drop_correlated : bool, default=True
        Whether to drop parameters that are correlated with d_max
        
    Returns:
    --------
    pd.DataFrame : Parameters dataframe
    """
    params_df = pd.read_csv(csv_path)
    
    if drop_correlated:
        # Drop parameters that are perfectly correlated with d_max
        correlated_params = ['frac_sat_soil_dsl_init', 'fates_leaf_stomatal_slope_medlyn']
        existing_correlated = [p for p in correlated_params if p in params_df.columns]
        if existing_correlated:
            params_df = params_df.drop(columns=existing_correlated)
            print(f"Dropped correlated parameters: {existing_correlated}")
    
    return params_df


def identify_complete_members(dataset, min_timesteps=15):
    """
    Identify ensemble members with complete time series data.
    
    Parameters:
    -----------
    dataset : xr.Dataset or xr.DataArray
        Dataset with ensemble and time dimensions
    min_timesteps : int, default=15
        Minimum number of timesteps required for a member to be considered complete
        
    Returns:
    --------
    np.ndarray : Array of ensemble member IDs with complete data
    """
    # Check which ensemble members have non-NaN values at the last required timestep
    if isinstance(dataset, xr.Dataset):
        # Get first data variable
        var_name = list(dataset.data_vars)[0]
        data = dataset[var_name]
    else:
        data = dataset
    
    complete_mask = ~np.isnan(data.isel(time=min_timesteps-1))
    complete_members = data['ensemble'].values[complete_mask]
    
    return complete_members


def calculate_derived_variable(datasets, operation):
    """
    Calculate derived variables from existing datasets.
    
    Parameters:
    -----------
    datasets : dict
        Dictionary of loaded datasets
    operation : str
        Operation to perform. Supported: 'RESTOM' (FSNT - FLNT), 'PRECT' (PRECC + PRECL)
        
    Returns:
    --------
    xr.DataArray : Calculated variable
    """
    if operation == 'RESTOM':
        if 'FSNT' in datasets and 'FLNT' in datasets:
            return datasets['FSNT']['FSNT'] - datasets['FLNT']['FLNT']
        else:
            raise ValueError("RESTOM requires FSNT and FLNT to be loaded")
    
    elif operation == 'PRECT':
        if 'PRECC' in datasets and 'PRECL' in datasets:
            return datasets['PRECC']['PRECC'] + datasets['PRECL']['PRECL']
        elif 'PRECT' in datasets:
            return datasets['PRECT']['PRECT']
        else:
            raise ValueError("PRECT requires either PRECC+PRECL or PRECT to be loaded")
    
    else:
        raise ValueError(f"Unknown operation: {operation}")


def filter_lhc_ensemble(lhc_ensemble, constraints):
    """
    Filter LHC ensemble based on multiple constraints on predicted variables.
    
    This function applies user-defined constraints to filter the LHC ensemble for members
    that satisfy all specified criteria. Constraints can be applied to both trends and 
    mean values of predicted variables.
    
    Parameters:
    -----------
    lhc_ensemble : pd.DataFrame
        LHC ensemble DataFrame from generate_lhc_ensemble()
    constraints : dict
        Dictionary defining constraints. Format:
        {
            'variable_name': {
                'trend': (min_val, max_val),  # optional
                'mean': (min_val, max_val),   # optional
                'abs_trend': max_val          # optional, for |trend| < max_val
            },
            ...
        }
        Use None for unbounded limits (e.g., (None, 0.5) for upper bound only)
        
    Returns:
    --------
    pd.DataFrame : Filtered LHC ensemble
    dict : Summary statistics with keys:
        - 'n_original': Original ensemble size
        - 'n_filtered': Filtered ensemble size
        - 'retention_pct': Percentage of members retained
        - 'constraints_applied': List of constraint descriptions
        
    Examples:
    ---------
    >>> # Constrain PRECT mean to 2.5-3.5 mm/day and tempga trend to 0-0.1 °C/year
    >>> constraints = {
    ...     'PRECT': {'mean': (2.5, 3.5)},
    ...     'tempga': {'trend': (0, 0.1)}
    ... }
    >>> filtered, stats = filter_lhc_ensemble(lhc_ensemble, constraints)
    
    >>> # Constrain RESTOM trend to near-zero and low ocean warming
    >>> constraints = {
    ...     'RESTOM': {'abs_trend': 0.5},  # |trend| < 0.5 W/m²
    ...     'tempga': {'trend': (None, 0.05), 'mean': (3.5, 4.0)}
    ... }
    >>> filtered, stats = filter_lhc_ensemble(lhc_ensemble, constraints)
    """
    import numpy as np
    
    # Start with full ensemble
    mask = np.ones(len(lhc_ensemble), dtype=bool)
    constraints_applied = []
    
    # Apply each constraint
    for var_name, var_constraints in constraints.items():
        
        # Check if trend constraint exists
        if 'trend' in var_constraints:
            col_name = f'predicted_{var_name}_trend'
            if col_name not in lhc_ensemble.columns:
                print(f"Warning: Column '{col_name}' not found in ensemble. Skipping constraint.")
                continue
            
            min_val, max_val = var_constraints['trend']
            if min_val is not None:
                mask &= (lhc_ensemble[col_name] >= min_val)
                constraints_applied.append(f"{var_name} trend >= {min_val}")
            if max_val is not None:
                mask &= (lhc_ensemble[col_name] <= max_val)
                constraints_applied.append(f"{var_name} trend <= {max_val}")
        
        # Check if mean constraint exists
        if 'mean' in var_constraints:
            col_name = f'predicted_{var_name}_mean'
            if col_name not in lhc_ensemble.columns:
                print(f"Warning: Column '{col_name}' not found in ensemble. Skipping constraint.")
                continue
            
            min_val, max_val = var_constraints['mean']
            if min_val is not None:
                mask &= (lhc_ensemble[col_name] >= min_val)
                constraints_applied.append(f"{var_name} mean >= {min_val}")
            if max_val is not None:
                mask &= (lhc_ensemble[col_name] <= max_val)
                constraints_applied.append(f"{var_name} mean <= {max_val}")
        
        # Check if absolute trend constraint exists
        if 'abs_trend' in var_constraints:
            col_name = f'predicted_{var_name}_trend'
            if col_name not in lhc_ensemble.columns:
                print(f"Warning: Column '{col_name}' not found in ensemble. Skipping constraint.")
                continue
            
            max_abs_val = var_constraints['abs_trend']
            mask &= (np.abs(lhc_ensemble[col_name]) <= max_abs_val)
            constraints_applied.append(f"|{var_name} trend| <= {max_abs_val}")
    
    # Apply mask to filter ensemble
    filtered_ensemble = lhc_ensemble[mask].copy()
    
    # Calculate statistics
    stats = {
        'n_original': len(lhc_ensemble),
        'n_filtered': len(filtered_ensemble),
        'retention_pct': 100 * len(filtered_ensemble) / len(lhc_ensemble),
        'constraints_applied': constraints_applied
    }
    
    return filtered_ensemble, stats


def generate_lhc_ensemble(params_df, regression_results, n_members=20000, seed=42):
    """
    Generate a large Latin Hypercube sampled ensemble and predict output variables.
    
    This function creates a space-filling design in the parameter space using Latin Hypercube Sampling,
    then uses trained regression models to predict both climate variable trends and mean values for 
    each synthetic member.
    
    Parameters:
    -----------
    params_df : pd.DataFrame
        Parameters dataframe used for training (to get parameter ranges)
    regression_results : dict
        Dictionary of regression results from fit_parameter_regression() for multiple variables
        Format: {variable_name: regression_result_dict}
    n_members : int, default=20000
        Number of LHC ensemble members to generate
    seed : int, default=42
        Random seed for reproducibility
        
    Returns:
    --------
    pd.DataFrame : LHC ensemble with columns:
        - 'lhc_member': Synthetic member ID (0 to n_members-1)
        - One column per parameter with sampled values
        - 'predicted_{var_name}_trend': Predicted trend for each variable
        - 'predicted_{var_name}_mean': Predicted mean value for each variable
    
    Example:
    --------
    >>> lhc_ensemble = generate_lhc_ensemble(params_df, all_results, n_members=20000)
    >>> # Filter for members with specific criteria
    >>> constraints = {'tempga': {'trend': (0, 0.1)}, 'PRECT': {'mean': (2.5, 3.5)}}
    >>> filtered, stats = filter_lhc_ensemble(lhc_ensemble, constraints)
    """
    from scipy.stats import qmc
    
    # Get parameter columns from first regression result
    first_var = list(regression_results.keys())[0]
    param_cols = regression_results[first_var]['param_columns']
    
    # Get parameter ranges from params_df
    param_ranges = {}
    for col in param_cols:
        param_ranges[col] = {
            'min': params_df[col].min(),
            'max': params_df[col].max(),
            'mean': params_df[col].mean(),
            'std': params_df[col].std()
        }
    
    print(f"Generating LHC ensemble with {n_members} members...")
    print(f"Parameter space: {len(param_cols)} dimensions")
    
    # Create Latin Hypercube sampler
    n_params = len(param_cols)
    sampler = qmc.LatinHypercube(d=n_params, seed=seed)
    lhc_sample = sampler.random(n=n_members)
    
    # Scale to parameter ranges
    lhc_params = np.zeros_like(lhc_sample)
    for i, param in enumerate(param_cols):
        lower = param_ranges[param]['min']
        upper = param_ranges[param]['max']
        lhc_params[:, i] = qmc.scale(lhc_sample[:, i:i+1], lower, upper).flatten()
    
    # Create DataFrame for LHC ensemble
    lhc_df = pd.DataFrame(lhc_params, columns=param_cols)
    lhc_df.insert(0, 'lhc_member', range(n_members))
    
    # Predict each variable using its regression model
    print(f"\nPredicting {len(regression_results)} variables (trend + mean):")
    for var_name, results in regression_results.items():
        if results is None:
            print(f"  {var_name:15s}: SKIPPED (no model)")
            continue
        
        # Get the models and prepare features
        model_trend = results['model']
        model_mean = results['model_mean']
        
        # Center parameters using the same means as training
        X_lhc = lhc_df[param_cols].values
        params_valid = results['params_valid']
        X_means = params_valid[param_cols].values.mean(axis=0)
        X_lhc_centered = X_lhc - X_means
        
        # Add dummy variable
        X_lhc_with_intercept = np.column_stack([np.ones(len(X_lhc_centered)), X_lhc_centered])
        
        # Predict TREND
        y_pred_trend = model_trend.predict(X_lhc_with_intercept)
        lhc_df[f'predicted_{var_name}_trend'] = y_pred_trend
        
        # Predict MEAN
        y_pred_mean = model_mean.predict(X_lhc_with_intercept)
        lhc_df[f'predicted_{var_name}_mean'] = y_pred_mean
        
        print(f"  {var_name:15s}: trend mean={y_pred_trend.mean():.6f}, std={y_pred_trend.std():.6f} | "
              f"value mean={y_pred_mean.mean():.6f}, std={y_pred_mean.std():.6f}")
    
    print(f"\nLHC ensemble generation complete!")
    print(f"  Total members: {len(lhc_df)}")
    print(f"  Parameters: {len(param_cols)}")
    print(f"  Predicted variables: {len([c for c in lhc_df.columns if c.startswith('predicted_')])}")
    print(f"  (Each variable has both _trend and _mean predictions)")
    
    return lhc_df


def fit_parameter_regression(data_array, params_df, time_range=(0, 5), 
                             normalize_by_range=False, return_predictions=True):
    """
    Fit linear regression models to predict both variable mean and trend from parameters.
    
    This function calculates both the mean value and linear trend over a specified time range 
    for each ensemble member, then fits separate regression models using unnormalized centered 
    parameters with a dummy variable for the ensemble mean.
    
    Parameters:
    -----------
    data_array : xr.DataArray
        Data array with 'ensemble' and 'time' dimensions
    params_df : pd.DataFrame
        Parameters dataframe with 'nmb_sim' column and parameter columns
    time_range : tuple of int, default=(0, 5)
        Time slice indices (start, end) for calculating trends. Default is years 1-5 (indices 0-4).
    normalize_by_range : bool, default=False
        If True, also compute coefficients normalized by parameter range
    return_predictions : bool, default=True
        If True, return predictions and metrics
        
    Returns:
    --------
    dict : Dictionary containing trend and mean regression results:
        TREND MODEL:
        - 'model': Fitted LinearRegression model for trend
        - 'trends': Array of calculated trends
        - 'valid_members': Array of member IDs with valid data
        - 'param_columns': List of parameter column names
        - 'coefficients': DataFrame with parameter coefficients for trend
        - 'mean_trend': Mean trend (intercept coefficient)
        - 'r2': R² score for trend (if return_predictions=True)
        - 'rmse': Root mean squared error for trend (if return_predictions=True)
        - 'predictions': Predicted trends (if return_predictions=True)
        - 'range_normalized_coefs': DataFrame with range-normalized coefficients (if normalize_by_range=True)
        
        MEAN MODEL:
        - 'model_mean': Fitted LinearRegression model for mean values
        - 'means': Array of calculated mean values
        - 'coefficients_mean': DataFrame with parameter coefficients for mean
        - 'mean_value': Mean of mean values (intercept coefficient)
        - 'r2_mean': R² score for mean (if return_predictions=True)
        - 'rmse_mean': Root mean squared error for mean (if return_predictions=True)
        - 'predictions_mean': Predicted means (if return_predictions=True)
        - 'range_normalized_coefs_mean': DataFrame with range-normalized coefficients for mean (if normalize_by_range=True)
    """
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import r2_score, mean_squared_error
    from scipy import stats
    
    # Calculate trends AND means for specified time range
    start_idx, end_idx = time_range
    trends = []
    means = []
    valid_members = []
    
    for i, member_id in enumerate(data_array['ensemble'].values):
        data_member = data_array.isel(ensemble=i, time=slice(start_idx, end_idx))
        # Check if we have valid data
        if not np.isnan(data_member.values).any():
            time_steps = np.arange(1, len(data_member) + 1)
            slope, intercept, r_value, p_value, std_err = stats.linregress(time_steps, data_member.values)
            trends.append(slope)
            means.append(data_member.mean().values.item())
            valid_members.append(member_id)
    
    trends = np.array(trends)
    means = np.array(means)
    valid_members = np.array(valid_members)
    
    # Get parameters for valid members
    params_valid = params_df[params_df['nmb_sim'].isin(valid_members)].copy()
    params_valid = params_valid.sort_values('nmb_sim')
    
    # Get parameter columns (exclude nmb_sim and is_complete)
    param_cols = [col for col in params_valid.columns if col not in ['nmb_sim', 'is_complete']]
    
    # Features (X) - unnormalized but centered (remove mean)
    X_raw = params_valid[param_cols].values
    X_centered = X_raw - X_raw.mean(axis=0)
    
    # Add dummy variable (column of ones) for the mean
    X_with_intercept = np.column_stack([np.ones(len(X_centered)), X_centered])
    
    # ============================================================
    # FIT TREND MODEL
    # ============================================================
    y_trend = trends
    
    # Fit linear regression model for trend
    model_trend = LinearRegression(fit_intercept=False)
    model_trend.fit(X_with_intercept, y_trend)
    
    # Extract coefficients
    mean_trend = model_trend.coef_[0]  # Dummy variable coefficient (mean trend)
    param_coefs_trend = model_trend.coef_[1:]  # Parameter coefficients
    
    # Create coefficient dataframe
    coef_df = pd.DataFrame({
        'Parameter': param_cols,
        'Coefficient': param_coefs_trend,
        'Abs_Coefficient': np.abs(param_coefs_trend)
    })
    coef_df = coef_df.sort_values('Abs_Coefficient', ascending=False)
    
    # ============================================================
    # FIT MEAN MODEL
    # ============================================================
    y_mean = means
    
    # Fit linear regression model for mean values
    model_mean = LinearRegression(fit_intercept=False)
    model_mean.fit(X_with_intercept, y_mean)
    
    # Extract coefficients
    mean_value = model_mean.coef_[0]  # Dummy variable coefficient (mean of means)
    param_coefs_mean = model_mean.coef_[1:]  # Parameter coefficients
    
    # Create coefficient dataframe for mean
    coef_df_mean = pd.DataFrame({
        'Parameter': param_cols,
        'Coefficient': param_coefs_mean,
        'Abs_Coefficient': np.abs(param_coefs_mean)
    })
    coef_df_mean = coef_df_mean.sort_values('Abs_Coefficient', ascending=False)
    
    # Prepare results dictionary
    results = {
        # Trend model
        'model': model_trend,
        'trends': trends,
        'valid_members': valid_members,
        'param_columns': param_cols,
        'coefficients': coef_df,
        'mean_trend': mean_trend,
        'X_with_intercept': X_with_intercept,
        'params_valid': params_valid,
        
        # Mean model
        'model_mean': model_mean,
        'means': means,
        'coefficients_mean': coef_df_mean,
        'mean_value': mean_value,
    }
    
    # Calculate predictions and metrics if requested
    if return_predictions:
        # Trend predictions
        y_pred_trend = model_trend.predict(X_with_intercept)
        r2_trend = r2_score(y_trend, y_pred_trend)
        rmse_trend = np.sqrt(mean_squared_error(y_trend, y_pred_trend))
        
        results['predictions'] = y_pred_trend
        results['r2'] = r2_trend
        results['rmse'] = rmse_trend
        
        # Mean predictions
        y_pred_mean = model_mean.predict(X_with_intercept)
        r2_mean = r2_score(y_mean, y_pred_mean)
        rmse_mean = np.sqrt(mean_squared_error(y_mean, y_pred_mean))
        
        results['predictions_mean'] = y_pred_mean
        results['r2_mean'] = r2_mean
        results['rmse_mean'] = rmse_mean
    
    # Calculate range-normalized coefficients if requested
    if normalize_by_range:
        param_ranges = {}
        for param in param_cols:
            param_ranges[param] = params_valid[param].max() - params_valid[param].min()
        
        # Range-normalized for TREND
        coef_df_range = coef_df.copy()
        coef_df_range['Range'] = coef_df_range['Parameter'].map(param_ranges)
        coef_df_range['Range_Normalized_Coef'] = coef_df_range['Coefficient'] * coef_df_range['Range']
        coef_df_range['Abs_Range_Normalized'] = np.abs(coef_df_range['Range_Normalized_Coef'])
        coef_df_range = coef_df_range.sort_values('Abs_Range_Normalized', ascending=False)
        
        results['range_normalized_coefs'] = coef_df_range
        
        # Range-normalized for MEAN
        coef_df_range_mean = coef_df_mean.copy()
        coef_df_range_mean['Range'] = coef_df_range_mean['Parameter'].map(param_ranges)
        coef_df_range_mean['Range_Normalized_Coef'] = coef_df_range_mean['Coefficient'] * coef_df_range_mean['Range']
        coef_df_range_mean['Abs_Range_Normalized'] = np.abs(coef_df_range_mean['Range_Normalized_Coef'])
        coef_df_range_mean = coef_df_range_mean.sort_values('Abs_Range_Normalized', ascending=False)
        
        results['range_normalized_coefs_mean'] = coef_df_range_mean
    
    return results


def plot_constrained_pairplot(lhc_ensemble, filtered_ensemble, constraints_dict, 
                               all_results, n_parameters=2, include_constrained_vars=True,
                               figsize=None, kde_levels=5, show_scatter=True, 
                               original_ensemble=None):
    """
    Create a pairplot comparing full LHC ensemble vs filtered ensemble with KDE contours.
    
    Parameters:
    -----------
    lhc_ensemble : pd.DataFrame
        Full LHC ensemble with parameter values and predicted variables
    filtered_ensemble : pd.DataFrame
        Filtered ensemble after applying constraints
    constraints_dict : dict
        Dictionary of constraints used for filtering (e.g., {'RESTOM': {'mean': (-0.5, 0.5)}})
    all_results : dict
        Dictionary of regression results for all variables (from fit_parameter_regression)
    n_parameters : int, default=2
        Number of top influential parameters to include in the pairplot
    include_constrained_vars : bool, default=True
        Whether to include the constrained variables in the pairplot
    figsize : tuple, optional
        Figure size (width, height). If None, calculated automatically
    kde_levels : int, default=5
        Number of KDE contour levels to plot for filtered ensemble
    show_scatter : bool, default=True
        Whether to show scatter plots in background. If False, only KDE contours are shown
    original_ensemble : pd.DataFrame, optional
        Original ensemble from actual simulations (e.g., 78 extended members) to overlay as scatter points
    
    Returns:
    --------
    g : sns.PairGrid
        Seaborn PairGrid object for further customization
    stats : dict
        Dictionary with plot statistics including:
        - 'n_full': number of members in full ensemble
        - 'n_filtered': number of members in filtered ensemble
        - 'retention_pct': percentage of members retained
        - 'top_parameters': list of top parameter names included
        - 'constrained_variables': list of constrained variable names
    """
    import seaborn as sns
    import matplotlib.pyplot as plt
    
    # Build list of constrained variables to visualize
    plot_vars = []
    param_labels = {}
    
    if include_constrained_vars:
        for var_name, constraint_dict in constraints_dict.items():
            for stat_type in constraint_dict.keys():
                if stat_type == 'trend':
                    col_name = f'predicted_{var_name}_trend'
                    label = f'{var_name} trend'
                elif stat_type == 'mean':
                    col_name = f'predicted_{var_name}_mean'
                    label = f'{var_name} mean'
                elif stat_type == 'abs_trend':
                    col_name = f'predicted_{var_name}_trend'
                    label = f'{var_name} trend'
                
                if col_name not in plot_vars and col_name in lhc_ensemble.columns:
                    plot_vars.append(col_name)
                    param_labels[col_name] = label
    
    # Get top N most important parameters across all constrained variables
    param_importance = {}
    for var_name in constraints_dict.keys():
        if var_name in all_results and all_results[var_name] is not None:
            # Aggregate importance across both trend and mean models
            for stat_type in constraints_dict[var_name].keys():
                if stat_type in ['mean', 'abs_trend']:
                    coef_col = 'range_normalized_coefs_mean' if stat_type == 'mean' else 'range_normalized_coefs'
                    if coef_col in all_results[var_name]:
                        for idx, row in all_results[var_name][coef_col].iterrows():
                            param = row['Parameter']
                            importance = abs(row['Range_Normalized_Coef' if 'Range_Normalized_Coef' in row else 'Coefficient'])
                            param_importance[param] = param_importance.get(param, 0) + importance
                elif stat_type == 'trend':
                    if 'range_normalized_coefs' in all_results[var_name]:
                        for idx, row in all_results[var_name]['range_normalized_coefs'].iterrows():
                            param = row['Parameter']
                            importance = abs(row['Range_Normalized_Coef' if 'Range_Normalized_Coef' in row else 'Coefficient'])
                            param_importance[param] = param_importance.get(param, 0) + importance
    
    # Sort parameters by total importance and select top N
    top_params = sorted(param_importance.items(), key=lambda x: x[1], reverse=True)[:n_parameters]
    top_param_names = [p[0] for p in top_params]
    
    print(f"Top {n_parameters} parameters across all constrained variables:")
    for param, importance in top_params:
        print(f"  {param}: {importance:.4f}")
    
    # Add parameter labels
    for param in top_param_names:
        param_labels[param] = param.replace('_', ' ')
    
    # Create combined dataset for plotting
    plot_columns = top_param_names + plot_vars
    lhc_plot = lhc_ensemble[plot_columns].copy()
    lhc_plot['Ensemble'] = 'Full LHC'
    
    filtered_plot = filtered_ensemble[plot_columns].copy()
    filtered_plot['Ensemble'] = 'Filtered'
    
    combined = pd.concat([lhc_plot, filtered_plot], ignore_index=True)
    
    # Calculate figure size if not provided
    if figsize is None:
        n_vars = len(plot_columns)
        figsize = (min(4 * n_vars, 24), min(4 * n_vars, 24))
    
    # Create pairplot with or without scatter points
    if show_scatter:
        g = sns.pairplot(
            combined,
            vars=plot_columns,
            hue='Ensemble',
            palette={'Full LHC': 'lightblue', 'Filtered': 'darkgreen'},
            plot_kws={'alpha': 0.3, 's': 20, 'edgecolor': 'none'},
            diag_kind='kde',
            diag_kws={'alpha': 0.6, 'linewidth': 2},
            corner=False,
        )
    else:
        # Use matplotlib directly for full control over axis limits
        n_vars = len(plot_columns)
        fig, axes = plt.subplots(n_vars, n_vars, figsize=figsize)
        
        # Store axes limits based on full LHC ensemble
        x_limits = {}
        y_limits = {}
        for var in plot_columns:
            data = lhc_plot[var].values
            var_min, var_max = data.min(), data.max()
            var_range = var_max - var_min
            x_limits[var] = (var_min - 0.05 * var_range, var_max + 0.05 * var_range)
            y_limits[var] = (var_min - 0.05 * var_range, var_max + 0.05 * var_range)
        
        # Plot each panel
        for i in range(n_vars):
            for j in range(n_vars):
                ax = axes[i, j] if n_vars > 1 else axes
                
                if i == j:
                    # DIAGONAL: Plot KDEs
                    var = plot_columns[i]
                    
                    # Plot KDE for Full LHC ensemble
                    full_data = lhc_plot[var].values
                    if len(full_data) > 0:
                        sns.kdeplot(data=full_data, ax=ax, color='lightblue', 
                                   alpha=0.6, linewidth=2, fill=False, label='Full LHC')
                    
                    # Plot KDE for Filtered ensemble
                    filtered_data = filtered_plot[var].values
                    if len(filtered_data) > 0:
                        sns.kdeplot(data=filtered_data, ax=ax, color='darkgreen', 
                                   alpha=0.8, linewidth=2.5, fill=False, label='Filtered')
                    
                    ax.set_xlim(x_limits[var])
                    ax.set_ylabel('Density', fontsize=9)
                    ax.set_xlabel('', fontsize=9)
                    if i == 0:
                        ax.legend(fontsize=8, loc='upper right')
                    
                else:
                    # OFF-DIAGONAL: Plot KDE contours
                    var_x = plot_columns[j]
                    var_y = plot_columns[i]
                    
                    # Plot KDE contours for filtered ensemble
                    try:
                        sns.kdeplot(
                            data=filtered_plot,
                            x=var_x,
                            y=var_y,
                            ax=ax,
                            levels=kde_levels,
                            color='darkgreen',
                            alpha=0.5,
                            linewidths=2
                        )
                    except:
                        pass
                    
                    # Set axis limits based on full LHC ensemble
                    ax.set_xlim(x_limits[var_x])
                    ax.set_ylim(y_limits[var_y])
                    ax.set_xlabel('', fontsize=9)
                    ax.set_ylabel('', fontsize=9)
        
        # Create a PairGrid-like object for compatibility
        class SimplePairGrid:
            def __init__(self, fig, axes):
                self.fig = fig
                self.axes = axes
        
        g = SimplePairGrid(fig, axes)
    
    # Overlay original ensemble scatter points if provided
    if original_ensemble is not None:
        # Check if run_length column exists to differentiate 5-year vs 15-year runs
        has_run_length = 'run_length' in original_ensemble.columns
        has_nmb_sim = 'nmb_sim' in original_ensemble.columns
        has_planned = 'planned_extension' in original_ensemble.columns
        
        if has_run_length:
            # Separate by run length and planned extensions
            orig_5yr = original_ensemble[original_ensemble['run_length'] == '5-year'].copy()
            orig_15yr = original_ensemble[original_ensemble['run_length'] == '15-year'].copy()
            
            # Further separate planned extensions from regular 5-year runs
            if has_planned:
                orig_planned = original_ensemble[original_ensemble['planned_extension']].copy()
                orig_5yr = orig_5yr[~orig_5yr.index.isin(orig_planned.index)]
                orig_15yr = orig_15yr[~orig_15yr.index.isin(orig_planned.index)]
            else:
                orig_planned = pd.DataFrame()
        else:
            # All are treated the same
            orig_5yr = pd.DataFrame()
            orig_15yr = original_ensemble.copy()
            orig_planned = pd.DataFrame()
        
        # Add scatter points to all subplots
        for i in range(len(plot_columns)):
            for j in range(len(plot_columns)):
                ax = g.axes[i, j]
                if i == j:
                    # Diagonal: add semi-transparent vertical lines for ensemble points
                    try:
                        # 5-year runs (grey, semi-transparent)
                        if len(orig_5yr) > 0:
                            for val in orig_5yr[plot_columns[i]]:
                                ax.axvline(val, color='grey', alpha=0.3, linewidth=0.8)
                        # 15-year runs (red, semi-transparent)
                        if len(orig_15yr) > 0:
                            for val in orig_15yr[plot_columns[i]]:
                                ax.axvline(val, color='red', alpha=0.4, linewidth=1.0)
                        # Planned extensions (yellow, semi-transparent)
                        if len(orig_planned) > 0:
                            for val in orig_planned[plot_columns[i]]:
                                ax.axvline(val, color='gold', alpha=0.4, linewidth=1.0)
                    except:
                        pass
                else:
                    # Off-diagonal: add scatter points
                    # 5-year runs (smaller grey circles, no edge, no labels)
                    if len(orig_5yr) > 0:
                        ax.scatter(orig_5yr[plot_columns[j]], 
                                  orig_5yr[plot_columns[i]],
                                  c='grey', s=50, alpha=0.5, 
                                  edgecolors='none',
                                  marker='o', zorder=10,
                                  label='5-year runs' if i == 0 and j == 1 else '')
                    # 15-year runs (red circles with labels)
                    if len(orig_15yr) > 0:
                        ax.scatter(orig_15yr[plot_columns[j]], 
                                  orig_15yr[plot_columns[i]],
                                  c='red', s=100, alpha=0.5, 
                                  edgecolors='none',
                                  marker='o', zorder=11,
                                  label='15-year runs' if i == 0 and j == 1 else '')
                    # Planned extensions (yellow circles with labels)
                    if len(orig_planned) > 0:
                        ax.scatter(orig_planned[plot_columns[j]], 
                                  orig_planned[plot_columns[i]],
                                  c='gold', s=100, alpha=0.5, 
                                  edgecolors='none',
                                  marker='o', zorder=12,
                                  label='Planned extensions' if i == 0 and j == 1 else '')
                    
                    # Add text labels with simulation numbers (only for extended and planned)
                    if has_nmb_sim and i != j:
                        # 15-year runs labels
                        if len(orig_15yr) > 0:
                            for idx, row in orig_15yr.iterrows():
                                x_val = row[plot_columns[j]]
                                y_val = row[plot_columns[i]]
                                nmb = int(row['nmb_sim'])
                                ax.text(x_val, y_val, str(nmb), fontsize=6, ha='center', va='center',
                                       color='white', weight='bold', zorder=13,
                                       bbox=dict(boxstyle='circle,pad=0.3', facecolor='red', alpha=0.8, edgecolor='none'))
                        
                        # Planned extensions labels
                        if len(orig_planned) > 0:
                            for idx, row in orig_planned.iterrows():
                                x_val = row[plot_columns[j]]
                                y_val = row[plot_columns[i]]
                                nmb = int(row['nmb_sim'])
                                ax.text(x_val, y_val, str(nmb), fontsize=6, ha='center', va='center',
                                       color='black', weight='bold', zorder=14,
                                       bbox=dict(boxstyle='circle,pad=0.3', facecolor='gold', alpha=0.9, edgecolor='none'))
    
    # Fix diagonal y-limits AFTER all overlays (vertical lines can mess up auto-scaling)
    for i in range(len(plot_columns)):
        ax = g.axes[i, i] if len(plot_columns) > 1 else g.axes
        # Get all y-data from KDE lines only (not vertical lines)
        all_lines = ax.get_lines()
        max_density = 0
        for line in all_lines:
            # Vertical lines have only 2 points, KDE lines have many
            ydata = line.get_ydata()
            if len(ydata) > 10:  # Only consider KDE lines (many points)
                max_density = max(max_density, ydata.max())
        
        # Set y-limits: 0 to 110% of max density
        if max_density > 0:
            ax.set_ylim(0, max_density * 1.1)
        else:
            ax.set_ylim(0, 1)  # Default if no data
    
    # Customize labels
    for i, ax_row in enumerate(g.axes):
        for j, ax in enumerate(ax_row):
            if i == len(g.axes) - 1:  # Bottom row
                var_name = plot_columns[j]
                ax.set_xlabel(param_labels[var_name], fontsize=11, fontweight='bold')
            if j == 0:  # Left column
                var_name = plot_columns[i]
                ax.set_ylabel(param_labels[var_name], fontsize=11, fontweight='bold')
    
    # Calculate statistics
    n_full = len(lhc_ensemble)
    n_filtered = len(filtered_ensemble)
    retention_pct = (n_filtered / n_full) * 100
    
    # Build constraint description for title
    constraint_desc = ', '.join([f'{var}' for var in constraints_dict.keys()])
    plt.suptitle(f'Pairplot: Top {n_parameters} Parameters + Constrained Variables ({constraint_desc})\n'
                 f'Full LHC: {n_full:,} | Filtered: {n_filtered:,} '
                 f'({retention_pct:.1f}% retained)',
                 fontsize=13, fontweight='bold', y=1.00)
    
    plt.tight_layout()
    
    # Return statistics
    stats = {
        'n_full': n_full,
        'n_filtered': n_filtered,
        'retention_pct': retention_pct,
        'top_parameters': top_param_names,
        'constrained_variables': list(constraints_dict.keys())
    }
    
    return g, stats


def refine_lhc_ensemble(lhc_ensemble, filtered_ensemble, regression_results, 
                        constraints_dict, n_additional=10000, method='convex_hull', 
                        seed=None):
    """
    Generate additional LHC samples focused on the parameter space region that satisfies constraints.
    
    This function implements several strategies to increase sampling density within the constrained region:
    1. 'convex_hull': Sample uniformly within the convex hull of filtered parameters
    2. 'gaussian': Sample from multivariate Gaussian fit to filtered parameters
    3. 'kde': Sample from kernel density estimate of filtered parameter distribution
    4. 'neighbor_lines': Sample along lines connecting near neighbors (recommended!)
    5. 'iterative': Iteratively sample and filter until target count reached
    
    Parameters:
    -----------
    lhc_ensemble : pd.DataFrame
        Original full LHC ensemble
    filtered_ensemble : pd.DataFrame
        Filtered ensemble after applying constraints
    regression_results : dict
        Dictionary of regression results for predicting variables
    constraints_dict : dict
        Dictionary of constraints to validate new samples
    n_additional : int, default=10000
        Number of additional samples to generate
    method : str, default='convex_hull'
        Sampling strategy: 'convex_hull', 'gaussian', 'kde', 'neighbor_lines', or 'iterative'
    seed : int, optional
        Random seed for reproducibility
        
    Returns:
    --------
    refined_ensemble : pd.DataFrame
        Combined ensemble with original filtered members plus new focused samples
    stats : dict
        Statistics about the refinement process
        
    Example:
    --------
    >>> # Initial broad sampling
    >>> lhc_ensemble = generate_lhc_ensemble(params_df, all_results, n_members=20000)
    >>> filtered, stats = filter_lhc_ensemble(lhc_ensemble, constraints)
    >>> 
    >>> # Increase density in constrained region
    >>> refined, refine_stats = refine_lhc_ensemble(
    ...     lhc_ensemble, filtered, all_results, constraints, 
    ...     n_additional=10000, method='convex_hull'
    ... )
    """
    from scipy.spatial import ConvexHull, Delaunay
    from scipy.stats import qmc
    
    if seed is not None:
        np.random.seed(seed)
    
    # Get parameter columns
    first_var = list(regression_results.keys())[0]
    param_cols = regression_results[first_var]['param_columns']
    
    print(f"\n{'='*70}")
    print(f"REFINING ENSEMBLE: {method.upper()} METHOD")
    print(f"{'='*70}")
    print(f"Filtered ensemble size: {len(filtered_ensemble)}")
    print(f"Target additional samples: {n_additional}")
    
    # Extract parameter values from filtered ensemble
    filtered_params = filtered_ensemble[param_cols].values
    n_params = len(param_cols)
    
    # Initialize storage for new samples
    new_samples = []
    n_generated = 0
    n_accepted = 0
    
    if method == 'convex_hull':
        print(f"\nComputing convex hull of {len(filtered_params)} filtered points...")
        
        if len(filtered_params) < n_params + 1:
            print(f"Warning: Need at least {n_params + 1} points for convex hull, only have {len(filtered_params)}")
            print("Falling back to 'gaussian' method")
            method = 'gaussian'
        else:
            try:
                # Compute convex hull
                hull = ConvexHull(filtered_params)
                delaunay = Delaunay(filtered_params[hull.vertices])
                
                print(f"Convex hull computed: {len(hull.vertices)} vertices, {len(hull.simplices)} simplices")
                print(f"Sampling uniformly within convex hull...")
                
                # Sample within bounding box and keep points in hull
                param_min = filtered_params.min(axis=0)
                param_max = filtered_params.max(axis=0)
                margin = 0.05 * (param_max - param_min)  # 5% margin
                
                while n_accepted < n_additional:
                    # Generate batch of candidates
                    batch_size = min(n_additional * 10, 100000)  # Oversample
                    candidates = np.random.uniform(
                        param_min - margin,
                        param_max + margin,
                        size=(batch_size, n_params)
                    )
                    n_generated += batch_size
                    
                    # Keep only points inside convex hull
                    inside = delaunay.find_simplex(candidates) >= 0
                    valid_candidates = candidates[inside]
                    
                    # Take what we need
                    n_take = min(len(valid_candidates), n_additional - n_accepted)
                    if n_take > 0:
                        new_samples.append(valid_candidates[:n_take])
                        n_accepted += n_take
                    
                    if n_generated > n_additional * 100:
                        print(f"Warning: Generated {n_generated} candidates but only accepted {n_accepted}")
                        print("Acceptance rate very low - consider different method")
                        break
                
            except Exception as e:
                print(f"Error computing convex hull: {e}")
                print("Falling back to 'gaussian' method")
                method = 'gaussian'
    
    if method == 'gaussian':
        print(f"\nFitting multivariate Gaussian to filtered parameters...")
        
        # Fit multivariate Gaussian
        mean = filtered_params.mean(axis=0)
        cov = np.cov(filtered_params.T)
        
        print(f"Sampling from fitted Gaussian distribution...")
        candidates = np.random.multivariate_normal(mean, cov, size=n_additional * 5)
        n_generated = len(candidates)
        
        # Keep samples within original parameter bounds
        param_min = lhc_ensemble[param_cols].min().values
        param_max = lhc_ensemble[param_cols].max().values
        
        valid = np.all((candidates >= param_min) & (candidates <= param_max), axis=1)
        valid_candidates = candidates[valid]
        
        n_take = min(len(valid_candidates), n_additional)
        new_samples = [valid_candidates[:n_take]]
        n_accepted = n_take
        
    elif method == 'kde':
        print(f"\nFitting KDE to filtered parameters...")
        from scipy.stats import gaussian_kde
        
        try:
            # Fit KDE (works best with < 10 dimensions)
            if n_params > 10:
                print(f"Warning: KDE with {n_params} dimensions may be slow/unreliable")
            
            kde = gaussian_kde(filtered_params.T)
            
            print(f"Sampling from KDE...")
            candidates = kde.resample(n_additional * 2).T
            n_generated = len(candidates)
            
            # Keep samples within original parameter bounds
            param_min = lhc_ensemble[param_cols].min().values
            param_max = lhc_ensemble[param_cols].max().values
            
            valid = np.all((candidates >= param_min) & (candidates <= param_max), axis=1)
            valid_candidates = candidates[valid]
            
            n_take = min(len(valid_candidates), n_additional)
            new_samples = [valid_candidates[:n_take]]
            n_accepted = n_take
            
        except Exception as e:
            print(f"Error with KDE: {e}")
            print("Falling back to 'gaussian' method")
            method = 'gaussian'
            # Run gaussian method
            mean = filtered_params.mean(axis=0)
            cov = np.cov(filtered_params.T)
            candidates = np.random.multivariate_normal(mean, cov, size=n_additional * 5)
            n_generated = len(candidates)
            param_min = lhc_ensemble[param_cols].min().values
            param_max = lhc_ensemble[param_cols].max().values
            valid = np.all((candidates >= param_min) & (candidates <= param_max), axis=1)
            valid_candidates = candidates[valid]
            n_take = min(len(valid_candidates), n_additional)
            new_samples = [valid_candidates[:n_take]]
            n_accepted = n_take
    
    elif method == 'neighbor_lines':
        print(f"\nSampling along lines between near neighbors in constrained set...")
        from sklearn.neighbors import NearestNeighbors
        
        # Determine number of neighbors to consider (adaptive based on ensemble size)
        k_neighbors = min(10, max(3, len(filtered_params) // 10))
        print(f"Using k={k_neighbors} nearest neighbors")
        
        # Fit nearest neighbors model
        nbrs = NearestNeighbors(n_neighbors=k_neighbors + 1, algorithm='ball_tree')
        nbrs.fit(filtered_params)
        distances, indices = nbrs.kneighbors(filtered_params)
        
        # For each point, sample along lines to its k nearest neighbors
        samples_per_point = max(1, n_additional // len(filtered_params))
        print(f"Generating ~{samples_per_point} samples per point")
        
        candidates_list = []
        for i in range(len(filtered_params)):
            point = filtered_params[i]
            # Skip self (index 0), use neighbors 1 to k
            neighbor_indices = indices[i, 1:k_neighbors+1]
            
            for neighbor_idx in neighbor_indices:
                neighbor = filtered_params[neighbor_idx]
                
                # Sample random points along the line between point and neighbor
                # Use multiple samples per pair for better coverage
                n_samples_per_pair = max(1, samples_per_point // k_neighbors)
                
                # Random interpolation factors: avoid exactly 0 and 1 (endpoints already in set)
                alphas = np.random.uniform(0.1, 0.9, size=n_samples_per_pair)
                
                for alpha in alphas:
                    # Linear interpolation: new_point = (1-alpha)*point + alpha*neighbor
                    new_point = (1 - alpha) * point + alpha * neighbor
                    candidates_list.append(new_point)
        
        candidates = np.array(candidates_list)
        n_generated = len(candidates)
        
        print(f"Generated {n_generated:,} candidate samples along neighbor lines")
        
        # Keep samples within original parameter bounds (should be satisfied, but check)
        param_min = lhc_ensemble[param_cols].min().values
        param_max = lhc_ensemble[param_cols].max().values
        
        valid = np.all((candidates >= param_min) & (candidates <= param_max), axis=1)
        valid_candidates = candidates[valid]
        
        print(f"Samples within bounds: {len(valid_candidates):,}")
        
        # Take up to n_additional samples
        n_take = min(len(valid_candidates), n_additional)
        
        # Shuffle to get random selection if we have more than needed
        if len(valid_candidates) > n_additional:
            shuffle_idx = np.random.permutation(len(valid_candidates))
            valid_candidates = valid_candidates[shuffle_idx]
        
        new_samples = [valid_candidates[:n_take]]
        n_accepted = n_take
    
    elif method == 'iterative':
        print(f"\nIterative LHC sampling with constraint filtering...")
        
        # Get parameter ranges from original LHC
        param_min = lhc_ensemble[param_cols].min().values
        param_max = lhc_ensemble[param_cols].max().values
        
        # Iteratively generate and filter until we have enough
        iteration = 0
        max_iterations = 10
        
        while n_accepted < n_additional and iteration < max_iterations:
            iteration += 1
            batch_size = max(1000, (n_additional - n_accepted) * 20)
            
            print(f"  Iteration {iteration}: Generating {batch_size} candidates...")
            
            # Generate new LHC sample
            sampler = qmc.LatinHypercube(d=n_params, seed=seed + iteration if seed else None)
            lhc_sample = sampler.random(n=batch_size)
            
            # Scale to parameter ranges
            candidates = np.zeros_like(lhc_sample)
            for i in range(n_params):
                candidates[:, i] = qmc.scale(lhc_sample[:, i:i+1], param_min[i], param_max[i]).flatten()
            
            n_generated += batch_size
            
            # Create temporary dataframe and predict variables
            temp_df = pd.DataFrame(candidates, columns=param_cols)
            temp_df.insert(0, 'lhc_member', range(len(temp_df)))
            
            # Predict variables
            for var_name, results in regression_results.items():
                if results is None:
                    continue
                
                # Center parameters using the same means as training
                X = temp_df[param_cols].values
                params_valid = results['params_valid']
                X_means = params_valid[param_cols].values.mean(axis=0)
                X_centered = X - X_means
                X_intercept = np.column_stack([np.ones(len(X_centered)), X_centered])
                
                # Predict trend and mean
                temp_df[f'predicted_{var_name}_trend'] = results['model'].predict(X_intercept)
                temp_df[f'predicted_{var_name}_mean'] = results['model_mean'].predict(X_intercept)
            
            # Apply constraints
            filtered_batch, _ = filter_lhc_ensemble(temp_df, constraints_dict)
            
            if len(filtered_batch) > 0:
                n_take = min(len(filtered_batch), n_additional - n_accepted)
                new_samples.append(filtered_batch[param_cols].values[:n_take])
                n_accepted += n_take
                print(f"    Accepted {n_take} samples (total: {n_accepted}/{n_additional})")
            else:
                print(f"    No samples passed constraints in this batch")
    
    # Combine new samples
    if len(new_samples) == 0:
        print("\nWarning: No new samples generated!")
        return filtered_ensemble.copy(), {
            'method': method,
            'n_requested': n_additional,
            'n_generated': n_generated,
            'n_accepted': 0,
            'acceptance_rate': 0.0,
            'final_size': len(filtered_ensemble)
        }
    
    new_params = np.vstack(new_samples)
    n_accepted = len(new_params)
    
    print(f"\n{'='*70}")
    print(f"REFINEMENT RESULTS")
    print(f"{'='*70}")
    print(f"Candidates generated: {n_generated:,}")
    print(f"Candidates accepted: {n_accepted:,}")
    print(f"Acceptance rate: {100 * n_accepted / n_generated:.2f}%")
    
    # Create dataframe for new samples
    new_df = pd.DataFrame(new_params, columns=param_cols)
    new_df.insert(0, 'lhc_member', range(len(filtered_ensemble), len(filtered_ensemble) + len(new_df)))
    
    # Predict variables for new samples
    print(f"\nPredicting variables for {len(new_df)} new samples...")
    for var_name, results in regression_results.items():
        if results is None:
            continue
        
        # Center parameters using the same means as training
        X = new_df[param_cols].values
        params_valid = results['params_valid']
        X_means = params_valid[param_cols].values.mean(axis=0)
        X_centered = X - X_means
        X_intercept = np.column_stack([np.ones(len(X_centered)), X_centered])
        
        # Predict trend and mean
        new_df[f'predicted_{var_name}_trend'] = results['model'].predict(X_intercept)
        new_df[f'predicted_{var_name}_mean'] = results['model_mean'].predict(X_intercept)
    
    # Combine with original filtered ensemble
    refined_ensemble = pd.concat([filtered_ensemble, new_df], ignore_index=True)
    
    stats = {
        'method': method,
        'n_requested': n_additional,
        'n_generated': n_generated,
        'n_accepted': n_accepted,
        'acceptance_rate': 100 * n_accepted / n_generated if n_generated > 0 else 0.0,
        'original_filtered_size': len(filtered_ensemble),
        'new_samples_size': len(new_df),
        'final_size': len(refined_ensemble)
    }
    
    print(f"\nFinal refined ensemble: {len(refined_ensemble):,} members")
    print(f"  Original filtered: {len(filtered_ensemble):,}")
    print(f"  New samples: {len(new_df):,}")
    
    return refined_ensemble, stats
