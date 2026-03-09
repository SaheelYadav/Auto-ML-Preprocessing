import pandas as pd
import numpy as np
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif, f_regression, mutual_info_classif
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from typing import Dict, Any, List, Tuple
import warnings
warnings.filterwarnings('ignore')

class FeatureEngineering:
    """
    Performs feature engineering tasks including feature selection and creation
    """
    
    def __init__(self):
        self.feature_selectors = {}
        self.feature_importance = {}
        self.engineered_features = {}
    
    def engineer(self, df: pd.DataFrame, target_column: str = None) -> pd.DataFrame:
        """
        Apply feature engineering to the dataset
        
        Args:
            df: Input DataFrame
            target_column: Name of target column (if applicable)
            
        Returns:
            DataFrame with engineered features
        """
        engineered_df = df.copy()
        
        # Step 1: Remove constant features
        engineered_df = self._remove_constant_features(engineered_df)
        
        # Step 2: Remove low variance features
        engineered_df = self._remove_low_variance_features(engineered_df)
        
        # Step 3: Remove highly correlated features
        engineered_df = self._remove_correlated_features(engineered_df)
        
        # Step 4: Create interaction features (for numeric columns)
        engineered_df = self._create_interaction_features(engineered_df)
        
        # Step 5: Create polynomial features (selective)
        engineered_df = self._create_polynomial_features(engineered_df)
        
        # Step 6: Create aggregation features (if applicable)
        engineered_df = self._create_aggregation_features(engineered_df)
        
        # Step 7: Advanced feature selection if target is provided
        if target_column and target_column in engineered_df.columns:
            engineered_df = self._advanced_feature_selection(engineered_df, target_column)
        
        return engineered_df
    
    def _remove_constant_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove features with zero variance (constant features)"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) == 0:
            return df
        
        # Check for constant features
        constant_features = []
        for col in numeric_cols:
            if df[col].nunique() <= 1:
                constant_features.append(col)
        
        if constant_features:
            df = df.drop(columns=constant_features)
            self.engineered_features['removed_constant'] = constant_features
        
        return df
    
    def _remove_low_variance_features(self, df: pd.DataFrame, threshold: float = 0.01) -> pd.DataFrame:
        """Remove features with low variance using VarianceThreshold"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) == 0:
            return df
        
        # Apply variance threshold
        selector = VarianceThreshold(threshold=threshold)
        
        try:
            # Fit and transform
            selected_features = selector.fit_transform(df[numeric_cols])
            selected_feature_names = numeric_cols[selector.get_support()]
            
            # Create new DataFrame with selected features
            result_df = df.drop(columns=numeric_cols)
            result_df[selected_feature_names] = selected_features
            
            # Store removed features info
            removed_features = [col for col in numeric_cols if col not in selected_feature_names]
            if removed_features:
                self.engineered_features['removed_low_variance'] = removed_features
            
            self.feature_selectors['variance_threshold'] = selector
            return result_df
            
        except Exception:
            # If variance threshold fails, return original DataFrame
            return df
    
    def _remove_correlated_features(self, df: pd.DataFrame, threshold: float = 0.95) -> pd.DataFrame:
        """Remove highly correlated features"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) < 2:
            return df
        
        # Calculate correlation matrix
        corr_matrix = df[numeric_cols].corr().abs()
        
        # Find highly correlated features
        upper_triangle = corr_matrix.where(
            np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
        )
        
        # Identify features to drop
        to_drop = [column for column in upper_triangle.columns 
                  if any(upper_triangle[column] > threshold)]
        
        if to_drop:
            df = df.drop(columns=to_drop)
            self.engineered_features['removed_correlated'] = to_drop
        
        return df
    
    def _create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create interaction features between numeric columns"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        # Limit to top 5 most variable numeric columns to avoid explosion
        if len(numeric_cols) > 5:
            variances = df[numeric_cols].var()
            top_cols = variances.nlargest(5).index
        else:
            top_cols = numeric_cols
        
        # Create interaction features (pairwise multiplication)
        interaction_features = []
        for i, col1 in enumerate(top_cols):
            for j, col2 in enumerate(top_cols):
                if i < j:  # Avoid duplicate pairs and self-interactions
                    interaction_name = f"{col1}_x_{col2}"
                    df[interaction_name] = df[col1] * df[col2]
                    interaction_features.append(interaction_name)
        
        if interaction_features:
            self.engineered_features['interaction_features'] = interaction_features
        
        return df
    
    def _create_polynomial_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create polynomial features for numeric columns"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        # Limit to top 3 most variable numeric columns
        if len(numeric_cols) > 3:
            variances = df[numeric_cols].var()
            top_cols = variances.nlargest(3).index
        else:
            top_cols = numeric_cols
        
        # Create squared features
        polynomial_features = []
        for col in top_cols:
            # Only create polynomial features if the column has reasonable range
            if df[col].std() > 0:
                squared_name = f"{col}_squared"
                df[squared_name] = df[col] ** 2
                polynomial_features.append(squared_name)
                
                # Create cubed features for columns with large variance
                if df[col].var() > 1.0:
                    cubed_name = f"{col}_cubed"
                    df[cubed_name] = df[col] ** 3
                    polynomial_features.append(cubed_name)
        
        if polynomial_features:
            self.engineered_features['polynomial_features'] = polynomial_features
        
        return df
    
    def _create_aggregation_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create aggregation features for groups of related columns"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) < 3:
            return df
        
        # Create statistical aggregation features
        aggregation_features = []
        
        # Row-wise statistics
        row_stats = df[numeric_cols].agg(['mean', 'std', 'min', 'max'], axis=1)
        row_stats.columns = ['row_mean', 'row_std', 'row_min', 'row_max']
        
        # Add row statistics to DataFrame
        for col in row_stats.columns:
            df[col] = row_stats[col]
            aggregation_features.append(col)
        
        # Create ratio features
        if len(numeric_cols) >= 2:
            # Create ratios between pairs of columns (avoid division by zero)
            for i, col1 in enumerate(numeric_cols[:3]):  # Limit to first 3 columns
                for j, col2 in enumerate(numeric_cols[:3]):
                    if i != j and (df[col2] != 0).all():
                        ratio_name = f"{col1}_div_{col2}"
                        df[ratio_name] = df[col1] / (df[col2] + 1e-8)  # Add small epsilon
                        aggregation_features.append(ratio_name)
        
        if aggregation_features:
            self.engineered_features['aggregation_features'] = aggregation_features
        
        return df
    
    def _advanced_feature_selection(self, df: pd.DataFrame, target_column: str, 
                                  k_best: int = 10) -> pd.DataFrame:
        """
        Perform advanced feature selection using statistical tests and model-based methods
        
        Args:
            df: DataFrame with features and target
            target_column: Name of target column
            k_best: Number of best features to select
            
        Returns:
            DataFrame with selected features
        """
        # Separate features and target
        X = df.drop(columns=[target_column])
        y = df[target_column]
        
        # Get numeric columns for feature selection
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) == 0:
            return df
        
        X_numeric = X[numeric_cols]
        
        try:
            # Determine if it's classification or regression
            if y.dtype == 'object' or y.nunique() < 20:
                # Classification
                selector = SelectKBest(score_func=f_classif, k=min(k_best, len(numeric_cols)))
                scoring_method = "f_classif"
            else:
                # Regression
                selector = SelectKBest(score_func=f_regression, k=min(k_best, len(numeric_cols)))
                scoring_method = "f_regression"
            
            # Fit selector
            X_selected = selector.fit_transform(X_numeric, y)
            selected_features = numeric_cols[selector.get_support()]
            
            # Get feature scores
            feature_scores = dict(zip(numeric_cols, selector.scores_))
            self.feature_importance[f'{scoring_method}_scores'] = feature_scores
            
            # Create new DataFrame with selected features
            result_df = df.drop(columns=numeric_cols)
            result_df[selected_features] = X_selected
            
            # Add target column back
            result_df[target_column] = y
            
            # Store removed features
            removed_features = [col for col in numeric_cols if col not in selected_features]
            if removed_features:
                self.engineered_features['advanced_selection_removed'] = removed_features
            
            self.feature_selectors['advanced_selector'] = selector
            return result_df
            
        except Exception as e:
            # If advanced selection fails, return original DataFrame
            print(f"Advanced feature selection failed: {str(e)}")
            return df
    
    def get_feature_importance(self) -> Dict[str, Dict[str, float]]:
        """Get feature importance scores"""
        return self.feature_importance
    
    def get_engineered_features_info(self) -> Dict[str, List[str]]:
        """Get information about engineered features"""
        return self.engineered_features
    
    def get_feature_selection_summary(self) -> Dict[str, Any]:
        """Get summary of feature selection process"""
        summary = {
            "engineered_features": self.engineered_features,
            "feature_importance": self.feature_importance,
            "selectors": {}
        }
        
        # Add information about fitted selectors
        for name, selector in self.feature_selectors.items():
            if hasattr(selector, 'get_support'):
                summary["selectors"][name] = {
                    "type": type(selector).__name__,
                    "selected_features": selector.get_support().sum(),
                    "total_features": len(selector.get_support())
                }
        
        return summary
