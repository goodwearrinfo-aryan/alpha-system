"""
Data Cleaner
Cleans and validates price data
"""
import pandas as pd
import numpy as np
from typing import List, Optional, Tuple
from scipy import stats


class DataCleaner:
    """
    Comprehensive data cleaning for financial time series
    """
    
    def __init__(
        self,
        max_gap_days: int = 5,
        outlier_std: float = 5.0,
        min_volume: float = 0,
        fill_method: str = 'ffill'
    ):
        self.max_gap_days = max_gap_days
        self.outlier_std = outlier_std
        self.min_volume = min_volume
        self.fill_method = fill_method
    
    def clean_prices(
        self,
        prices: pd.DataFrame,
        tickers: Optional[List[str]] = None,
        volumes: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """
        Clean price data
        
        Args:
            prices: DataFrame with dates as index, tickers as columns
            tickers: Expected tickers (for validation)
            volumes: Optional volume data for additional checks
            
        Returns:
            Cleaned price DataFrame
        """
        df = prices.copy()
        
        # 1. Ensure proper index
        df = self._ensure_datetime_index(df)
        
        # 2. Validate tickers
        if tickers:
            df = self._validate_tickers(df, tickers)
        
        # 3. Remove duplicate dates
        df = self._remove_duplicate_dates(df)
        
        # 4. Handle missing values
        df = self._handle_missing(df)
        
        # 5. Remove outliers
        df = self._remove_outliers(df)
        
        # 6. Check for gaps
        df = self._check_gaps(df)
        
        # 7. Validate price sanity
        df = self._validate_prices(df)
        
        # 8. Sort and finalize
        df = df.sort_index()
        
        return df
    
    def _ensure_datetime_index(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ensure index is proper DatetimeIndex"""
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)
        df.index.name = 'date'
        return df
    
    def _validate_tickers(
        self,
        df: pd.DataFrame,
        expected: List[str]
    ) -> pd.DataFrame:
        """Validate and align tickers"""
        # Check for missing expected tickers
        missing = set(expected) - set(df.columns)
        if missing:
            print(f"Warning: Missing tickers in data: {missing}")
        
        # Check for unexpected tickers
        extra = set(df.columns) - set(expected)
        if extra:
            print(f"Warning: Extra tickers in data: {extra}")
        
        # Reorder columns to match expected
        available = [t for t in expected if t in df.columns]
        return df[available]
    
    def _remove_duplicate_dates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove duplicate dates, keeping last"""
        if df.index.has_duplicates:
            print(f"Warning: Found {df.index.duplicated().sum()} duplicate dates")
            df = df[~df.index.duplicated(keep='last')]
        return df
    
    def _handle_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        """Handle missing values"""
        missing_before = df.isnull().sum().sum()
        
        if self.fill_method == 'ffill':
            df = df.ffill()
        elif self.fill_method == 'bfill':
            df = df.bfill()
        elif self.fill_method == 'interpolate':
            df = df.interpolate(method='time')
        elif self.fill_method == 'both':
            df = df.ffill().bfill()
        
        missing_after = df.isnull().sum().sum()
        if missing_before > 0:
            print(f"Filled {missing_before - missing_after} missing values")
        
        # Drop columns that are still all NaN
        df = df.dropna(axis=1, how='all')
        
        return df
    
    def _remove_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove outliers using robust z-score"""
        returns = df.pct_change()
        
        # Calculate robust z-score (using median and MAD)
        median = returns.median()
        mad = (returns - median).abs().median()
        
        # Avoid division by zero
        mad = mad.replace(0, np.nan)
        z_scores = (returns - median) / (1.4826 * mad)
        
        # Mark outliers
        outlier_mask = z_scores.abs() > self.outlier_std
        
        if outlier_mask.any().any():
            n_outliers = outlier_mask.sum().sum()
            print(f"Warning: Found {n_outliers} outliers ({self.outlier_std} sigma)")
            
            # Replace outliers with NaN then forward fill
            returns_clean = returns.mask(outlier_mask)
            df_clean = (1 + returns_clean).cumprod() * df.iloc[0]
            df = df_clean.ffill()
        
        return df
    
    def _check_gaps(self, df: pd.DataFrame) -> pd.DataFrame:
        """Check for gaps in time series"""
        # Expected frequency
        freq = pd.infer_freq(df.index)
        if freq is None:
            # Try to infer from differences
            diffs = df.index.to_series().diff().dropna()
            median_diff = diffs.median()
            freq = median_diff
        
        if freq is not None:
            expected_index = pd.date_range(
                start=df.index.min(),
                end=df.index.max(),
                freq=freq
            )
            
            missing_dates = expected_index.difference(df.index)
            if len(missing_dates) > 0:
                print(f"Warning: {len(missing_dates)} missing dates in expected range")
                
                # Reindex to fill gaps
                df = df.reindex(expected_index)
                df = self._handle_missing(df)
        
        return df
    
    def _validate_prices(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate price sanity"""
        # Check for negative or zero prices
        invalid = (df <= 0).any()
        if invalid.any():
            bad_tickers = invalid[invalid].index.tolist()
            print(f"Warning: Non-positive prices for: {bad_tickers}")
            df = df.drop(columns=bad_tickers)
        
        # Check for extreme price changes (>50% in one day)
        returns = df.pct_change()
        extreme = (returns.abs() > 0.5).any()
        if extreme.any():
            extreme_tickers = extreme[extreme].index.tolist()
            print(f"Warning: Extreme daily moves for: {extreme_tickers}")
        
        # Check for stale prices (no change for many days)
        stale_threshold = 10
        unchanged = (returns.abs() < 1e-10).rolling(stale_threshold).sum()
        stale = (unchanged >= stale_threshold).any()
        if stale.any():
            stale_tickers = stale[stale].index.tolist()
            print(f"Warning: Stale prices for: {stale_tickers}")
        
        return df
    
    def clean_returns(
        self,
        returns: pd.DataFrame,
        winsorize: float = 0.01
    ) -> pd.DataFrame:
        """Clean returns data"""
        df = returns.copy()
        
        # Winsorize extreme returns
        if winsorize > 0:
            lower = df.quantile(winsorize)
            upper = df.quantile(1 - winsorize)
            df = df.clip(lower, upper, axis=1)
        
        # Remove infinite values
        df = df.replace([np.inf, -np.inf], np.nan)
        
        return df.dropna(how='all')
    
    def align_data(
        self,
        *dataframes: pd.DataFrame,
        how: str = 'inner'
    ) -> List[pd.DataFrame]:
        """Align multiple DataFrames to common index and columns"""
        if len(dataframes) < 2:
            return list(dataframes)
        
        # Find common index and columns
        common_index = dataframes[0].index
        common_cols = dataframes[0].columns
        
        for df in dataframes[1:]:
            if how == 'inner':
                common_index = common_index.intersection(df.index)
                common_cols = common_cols.intersection(df.columns)
            elif how == 'outer':
                common_index = common_index.union(df.index)
                common_cols = common_cols.union(df.columns)
        
        # Reindex all
        aligned = []
        for df in dataframes:
            aligned.append(df.reindex(index=common_index, columns=common_cols))
        
        return aligned
    
    def resample(
        self,
        df: pd.DataFrame,
        freq: str,
        method: str = 'last'
    ) -> pd.DataFrame:
        """Resample to different frequency"""
        if method == 'last':
            return df.resample(freq).last()
        elif method == 'first':
            return df.resample(freq).first()
        elif method == 'ohlc':
            return df.resample(freq).ohlc()
        elif method == 'sum':
            return df.resample(freq).sum()
        else:
            return df.resample(freq).apply(method)
    
    def get_data_quality_report(self, df: pd.DataFrame) -> dict:
        """Generate data quality report"""
        returns = df.pct_change().dropna(how='all')
        
        return {
            'shape': df.shape,
            'date_range': (df.index.min(), df.index.max()),
            'frequency': pd.infer_freq(df.index),
            'missing_pct': df.isnull().mean().mean(),
            'tickers': df.columns.tolist(),
            'returns_stats': {
                'mean': returns.mean().mean(),
                'std': returns.std().mean(),
                'skew': returns.skew().mean(),
                'kurtosis': returns.kurtosis().mean(),
            },
            'outliers': (returns.abs() > 3 * returns.std()).sum().sum(),
            'zero_returns': (returns.abs() < 1e-10).sum().sum(),
            'negative_prices': (df <= 0).sum().sum(),
        }