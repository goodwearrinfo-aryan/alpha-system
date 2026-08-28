"""
Ensemble Models
Voting, stacking, blending, and dynamic weighting ensembles
"""
import pandas as pd
import numpy as np
from typing import List, Optional, Dict, Any
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

from .base import BaseModel


class VotingEnsemble(BaseModel):
    """
    Voting Ensemble (averaging predictions)
    """
    
    def __init__(
        self,
        models: List[BaseModel],
        weights: Optional[List[float]] = None,
        **kwargs
    ):
        super().__init__(name="VotingEnsemble", **kwargs)
        self.models = models
        self.weights = weights
        self.is_fitted = False
        
        # Validate models
        if not self.models:
            raise ValueError("At least one model must be provided")
        
        # Set weights
        if self.weights is None:
            self.weights = [1.0] * len(self.models)
        elif len(self.weights) != len(self.models):
            raise ValueError("Number of weights must match number of models")
        
        # Normalize weights
        total_weight = sum(self.weights)
        self.weights = [w / total_weight for w in self.weights]
    
    def fit(self, X: pd.DataFrame, y: pd.Series, **kwargs):
        """Fit all models in the ensemble"""
        # Handle missing values
        X_clean = X.fillna(0)
        y_clean = y.fillna(0)
        
        # Fit each model
        for i, model in enumerate(self.models):
            try:
                model.fit(X_clean, y_clean, **kwargs)
            except Exception as e:
                print(f"Warning: Model {model.name} failed to fit: {e}")
                # Mark this model as failed by setting its weight to 0
                self.weights[i] = 0
        
        # Renormalize weights after removing failed models
        total_weight = sum(self.weights)
        if total_weight > 0:
            self.weights = [w / total_weight for w in self.weights]
        else:
            # All models failed - equal weights
            self.weights = [1.0 / len(self.models)] * len(self.models)
        
        self.is_fitted = True
        return self
    
    def predict(self, X: pd.DataFrame) -> pd.Series:
        """Make predictions using weighted average"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        # Handle missing values
        X_clean = X.fillna(0)
        
        # Get predictions from each model
        predictions = []
        weights = []
        
        for i, model in enumerate(self.models):
            if hasattr(model, 'is_fitted') and model.is_fitted:
                try:
                    pred = model.predict(X_clean)
                    predictions.append(pred.values)
                    weights.append(self.weights[i])
                except Exception as e:
                    print(f"Warning: Model {model.name} failed to predict: {e}")
                    # Skip this model
            else:
                # Model not fitted - skip
                pass
        
        if not predictions:
            raise ValueError("No models available for prediction")
        
        # Weighted average
        predictions_array = np.array(predictions)
        weights_array = np.array(weights)
        
        # Reshape weights for broadcasting
        weights_array = weights_array.reshape(-1, 1, 1) if predictions_array.ndim == 3 else weights_array.reshape(-1, 1)
        
        weighted_sum = np.sum(predictions_array * weights_array, axis=0)
        weights_sum = np.sum(weights_array, axis=0)
        
        # Avoid division by zero
        weights_sum = np.where(weights_sum == 0, 1, weights_sum)
        ensemble_prediction = weighted_sum / weights_sum
        
        return pd.Series(ensemble_prediction.flatten(), index=X.index, name=self.name)


class StackingEnsemble(BaseModel):
    """
    Stacking Ensemble (meta-model trained on base model predictions)
    """
    
    def __init__(
        self,
        models: List[BaseModel],
        meta_model: Optional[BaseModel] = None,
        use_features: bool = False,
        **kwargs
    ):
        super().__init__(name="StackingEnsemble", **kwargs)
        self.models = models
        self.meta_model = meta_model
        self.use_features = use_features  # Whether to include original features in meta-model
        self.is_fitted = False
        
        # Validate models
        if not self.models:
            raise ValueError("At least one base model must be provided")
        
        # Set default meta-model if not provided
        if self.meta_model is None:
            from .linear import RidgeRegression
            self.meta_model = RidgeRegression(alpha=1.0)
    
    def fit(self, X: pd.DataFrame, y: pd.Series, **kwargs):
        """Fit the stacking ensemble"""
        from sklearn.model_selection import KFold
        
        # Handle missing values
        X_clean = X.fillna(0)
        y_clean = y.fillna(0)
        
        # Generate out-of-fold predictions for training meta-model
        n_samples = len(X_clean)
        n_models = len(self.models)
        
        # Create array to hold out-of-fold predictions
        oof_predictions = np.zeros((n_samples, n_models))
        
        # Use K-fold cross-validation to generate out-of-fold predictions
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        
        for model_idx, model in enumerate(self.models):
            print(f"Training base model {model_idx+1}/{n_models}: {model.name}")
            
            for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X_clean)):
                # Split data
                X_train = X_clean.iloc[train_idx]
                y_train = y_clean.iloc[train_idx]
                X_val = X_clean.iloc[val_idx]
                
                # Create fresh instance of model for this fold
                model_copy = type(model)(**model.get_params())
                
                # Fit model
                model_copy.fit(X_train, y_train, **kwargs)
                
                # Predict on validation fold
                val_pred = model_copy.predict(X_val)
                oof_predictions[val_idx, model_idx] = val_pred.values
        
        # Prepare meta-model training data
        if self.use_features:
            # Include original features
            meta_X = np.hstack([X_clean.values, oof_predictions])
        else:
            # Use only base model predictions
            meta_X = oof_predictions
        
        meta_y = y_clean.values
        
        # Fit meta-model
        print(f"Training meta-model: {self.meta_model.name}")
        self.meta_model.fit(pd.DataFrame(meta_X), pd.Series(meta_y, index=y_clean.index), **kwargs)
        
        # Now train base models on full data
        print("Training base models on full data...")
        for model in self.models:
            try:
                model.fit(X_clean, y_clean, **kwargs)
            except Exception as e:
                print(f"Warning: Model {model.name} failed to fit on full data: {e}")
        
        self.is_fitted = True
        return self
    
    def predict(self, X: pd.DataFrame) -> pd.Series:
        """Make predictions using the stacking ensemble"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        # Handle missing values
        X_clean = X.fillna(0)
        
        # Get base model predictions
        base_predictions = []
        for model in self.models:
            if hasattr(model, 'is_fitted') and model.is_fitted:
                try:
                    pred = model.predict(X_clean)
                    base_predictions.append(pred.values)
                except Exception as e:
                    print(f"Warning: Model {model.name} failed to predict: {e}")
                    # Use zeros for failed models
                    base_predictions.append(np.zeros(len(X_clean)))
            else:
                # Model not fitted - use zeros
                base_predictions.append(np.zeros(len(X_clean)))
        
        # Prepare meta-model input
        if self.use_features:
            # Include original features
            meta_X = np.hstack([X_clean.values, np.array(base_predictions).T])
        else:
            # Use only base model predictions
            meta_X = np.array(base_predictions).T
        
        # Make prediction using meta-model
        meta_prediction = self.meta_model.predict(pd.DataFrame(meta_X))
        
        return meta_prediction


class BlendingEnsemble(BaseModel):
    """
    Blending Ensemble (holdout set for meta-model training)
    """
    
    def __init__(
        self,
        models: List[BaseModel],
        meta_model: Optional[BaseModel] = None,
        blend_frac: float = 0.2,
        **kwargs
    ):
        super().__init__(name="BlendingEnsemble", **kwargs)
        self.models = models
        self.meta_model = meta_model
        self.blend_frac = blend_frac  # Fraction of data to hold out for blending
        self.is_fitted = False
        
        # Validate models
        if not self.models:
            raise ValueError("At least one base model must be provided")
        
        # Set default meta-model if not provided
        if self.meta_model is None:
            from .linear import RidgeRegression
            self.meta_model = RidgeRegression(alpha=1.0)
    
    def fit(self, X: pd.DataFrame, y: pd.Series, **kwargs):
        """Fit the blending ensemble"""
        # Handle missing values
        X_clean = X.fillna(0)
        y_clean = y.fillna(0)
        
        # Split data into training and blending sets
        n_samples = len(X_clean)
        n_blend = int(n_samples * self.blend_frac)
        
        # Shuffle indices
        indices = np.random.permutation(n_samples)
        blend_indices = indices[:n_blend]
        train_indices = indices[n_blend:]
        
        # Split data
        X_train = X_clean.iloc[train_indices]
        y_train = y_clean.iloc[train_indices]
        X_blend = X_clean.iloc[blend_indices]
        y_blend = y_clean.iloc[blend_indices]
        
        # Train base models on training set
        print("Training base models on training set...")
        for model in self.models:
            try:
                model.fit(X_train, y_train, **kwargs)
            except Exception as e:
                print(f"Warning: Model {model.name} failed to fit: {e}")
        
        # Prepare blending set predictions
        print("Generating blending set predictions...")
        blend_predictions = []
        for model in self.models:
            if hasattr(model, 'is_fitted') and model.is_fitted:
                try:
                    pred = model.predict(X_blend)
                    blend_predictions.append(pred.values)
                except Exception as e:
                    print(f"Warning: Model {model.name} failed to predict on blend set: {e}")
                    # Use zeros for failed models
                    blend_predictions.append(np.zeros(len(X_blend)))
            else:
                # Model not fitted - use zeros
                blend_predictions.append(np.zeros(len(X_blend)))
        
        # Prepare meta-model training data
        if len(blend_predictions) > 0:
            blend_predictions_array = np.array(blend_predictions).T
            
            if len(X_blend) > 0:
                # Include original features
                meta_X = np.hstack([X_blend.values, blend_predictions_array])
            else:
                # Use only base model predictions
                meta_X = blend_predictions_array
            
            meta_y = y_blend.values
            
            # Fit meta-model
            print(f"Training meta-model: {self.meta_model.name}")
            self.meta_model.fit(pd.DataFrame(meta_X), pd.Series(meta_y, index=y_blend.index), **kwargs)
        
        # Retrain base models on full data
        print("Retraining base models on full data...")
        for model in self.models:
            try:
                model.fit(X_clean, y_clean, **kwargs)
            except Exception as e:
                print(f"Warning: Model {model.name} failed to refit on full data: {e}")
        
        self.is_fitted = True
        return self
    
    def predict(self, X: pd.DataFrame) -> pd.Series:
        """Make predictions using the blending ensemble"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        # Handle missing values
        X_clean = X.fillna(0)
        
        # Get base model predictions
        base_predictions = []
        for model in self.models:
            if hasattr(model, 'is_fitted') and model.is_fitted:
                try:
                    pred = model.predict(X_clean)
                    base_predictions.append(pred.values)
                except Exception as e:
                    print(f"Warning: Model {model.name} failed to predict: {e}")
                    # Use zeros for failed models
                    base_predictions.append(np.zeros(len(X_clean)))
            else:
                # Model not fitted - use zeros
                base_predictions.append(np.zeros(len(X_clean)))
        
        if len(base_predictions) == 0:
            raise ValueError("No models available for prediction")
        
        # Prepare meta-model input
        base_predictions_array = np.array(base_predictions).T
        
        if len(X_clean) > 0:
            # Include original features
            meta_X = np.hstack([X_clean.values, base_predictions_array])
        else:
            # Use only base model predictions
            meta_X = base_predictions_array
        
        # Make prediction using meta-model
        meta_prediction = self.meta_model.predict(pd.DataFrame(meta_X))
        
        return meta_prediction


class DynamicWeightingEnsemble(BaseModel):
    """
    Dynamic Weighting Ensemble (weights based on recent performance)
    """
    
    def __init__(
        self,
        models: List[BaseModel],
        lookback: int = 20,
        weighting_method: str = 'ic',  # ic, mse, sharpe
        **kwargs
    ):
        super().__init__(name="DynamicWeightingEnsemble", **kwargs)
        self.models = models
        self.lookback = lookback
        self.weighting_method = weighting_method
        self.is_fitted = False
        self.weights_history = []  # History of weights over time
        
        # Validate models
        if not self.models:
            raise ValueError("At least one model must be provided")
        
        # Initialize equal weights
        self.weights = [1.0 / len(self.models)] * len(self.models)
    
    def fit(self, X: pd.DataFrame, y: pd.Series, **kwargs):
        """Fit all models in the ensemble"""
        # Handle missing values
        X_clean = X.fillna(0)
        y_clean = y.fillna(0)
        
        # Fit each model
        for model in self.models:
            try:
                model.fit(X_clean, y_clean, **kwargs)
            except Exception as e:
                print(f"Warning: Model {model.name} failed to fit: {e}")
        
        self.is_fitted = True
        return self
    
    def predict(self, X: pd.DataFrame, y_true: Optional[pd.Series] = None) -> pd.Series:
        """Make predictions using dynamic weighting"""
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        # Handle missing values
        X_clean = X.fillna(0)
        
        # Update weights if we have true values
        if y_true is not None:
            self._update_weights(X_clean, y_true)
        
        # Handle missing values
        X_clean = X.fillna(0)
        
        # Get predictions from each model
        predictions = []
        valid_weights = []
        
        for i, model in enumerate(self.models):
            if hasattr(model, 'is_fitted') and model.is_fitted:
                try:
                    pred = model.predict(X_clean)
                    predictions.append(pred.values)
                    valid_weights.append(self.weights[i])
                except Exception as e:
                    print(f"Warning: Model {model.name} failed to predict: {e}")
                    # Skip this model in prediction
            else:
                # Model not fitted - skip
                pass
        
        if not predictions:
            raise ValueError("No models available for prediction")
        
        # Weighted average
        predictions_array = np.array(predictions)
        weights_array = np.array(valid_weights)
        
        # Reshape weights for broadcasting
        weights_array = weights_array.reshape(-1, 1, 1) if predictions_array.ndim == 3 else weights_array.reshape(-1, 1)
        
        weighted_sum = np.sum(predictions_array * weights_array, axis=0)
        weights_sum = np.sum(weights_array, axis=0)
        
        # Avoid division by zero
        weights_sum = np.where(weights_sum == 0, 1, weights_sum)
        ensemble_prediction = weighted_sum / weights_sum
        
        return pd.Series(ensemble_prediction.flatten(), index=X.index, name=self.name)
    
    def _update_weights(self, X: pd.DataFrame, y: pd.Series):
        """Update model weights based on recent performance"""
        # Get predictions from each model
        predictions = []
        valid_indices = []
        
        for i, model in enumerate(self.models):
            if hasattr(model, 'is_fitted') and model.is_fitted:
                try:
                    pred = model.predict(X)
                    predictions.append(pred.values)
                    valid_indices.append(i)
                except Exception as e:
                    print(f"Warning: Model {model.name} failed to predict for weight update: {e}")
            else:
                # Model not fitted - skip
                pass
        
        if not predictions:
            return  # No valid models to update weights for
        
        # Calculate performance metrics for each model
        performances = []
        
        for pred in predictions:
            if self.weighting_method == 'ic':
                # Information Correlation
                ic = np.corrcoef(pred, y.values)[0, 1]
                performances.append(abs(ic) if not np.isnan(ic) else 0)
            elif self.weighting_method == 'mse':
                # Mean Squared Error (lower is better, so we'll invert)
                mse = mean_squared_error(y, pred)
                performances.append(1.0 / (1.0 + mse))  # Transform to higher=better
            elif self.weighting_method == 'sharpe':
                # Sharpe ratio of predictions (assuming predictions are returns-like)
                if np.std(pred) > 0:
                    sharpe = np.mean(pred) / np.std(pred)
                    performances.append(abs(sharpe))
                else:
                    performances.append(0)
            else:
                # Default to equal weighting
                performances.append(1.0)
        
        # Convert performances to weights (softermax)
        performances = np.array(performances)
        # Shift to make all positive for softmax
        min_perf = np.min(performances)
        if min_perf < 0:
            performances = performances - min_perf + 1e-8
        
        # Apply softmax with temperature
        temperature = 1.0
        exp_performances = np.exp(performances / temperature)
        weights = exp_performances / np.sum(exp_performances)
        
        # Update weights
        for i, idx in enumerate(valid_indices):
            self.weights[idx] = weights[i]
        
        # Store weights history
        self.weights_history.append(self.weights.copy())
        
        # Limit history length
        if len(self.weights_history) > 1000:
            self.weights_history = self.weights_history[-1000:]


# Base model class for models module
class BaseModel:
    """
    Base class for all models
    """
    
    def __init__(self, name: str = "BaseModel", **kwargs):
        self.name = name
        self.is_fitted = False
        self.params = kwargs
    
    def get_params(self) -> Dict[str, Any]:
        """Get model parameters"""
        return self.params.copy()
    
    def set_params(self, **params):
        """Set model parameters"""
        self.params.update(params)