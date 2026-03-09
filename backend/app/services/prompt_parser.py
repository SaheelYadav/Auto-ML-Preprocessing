import re
from typing import List, Dict, Any

class PromptParser:
    """
    Parses natural language prompts to extract ML preprocessing steps
    """
    
    def __init__(self, prompt: str):
        self.prompt = prompt.lower() if prompt else ""
        
        # Define keyword mappings for preprocessing steps
        self.keyword_mappings = {
            # Missing values
            "missing_values": ["missing values", "missing data", "null values", "na values", "handle missing", "fill missing"],
            "fill_mean": ["fill mean", "mean imputation", "replace with mean"],
            "fill_median": ["fill median", "median imputation", "replace with median"],
            "fill_mode": ["fill mode", "mode imputation", "replace with mode"],
            "fill_constant": ["fill constant", "replace with constant", "fill with"],
            "drop_missing": ["drop missing", "remove missing", "delete missing"],
            
            # Categorical encoding
            "encode_categorical": ["encode categorical", "categorical encoding", "one hot encode", "one-hot encoding", "label encode"],
            "one_hot": ["one hot", "one-hot", "dummy variables"],
            "label_encode": ["label encode", "ordinal encode", "factorize"],
            
            # Scaling
            "scale_features": ["scale features", "feature scaling", "normalize", "standardize"],
            "standard_scaler": ["standard scaler", "standardize", "z-score", "standard scaling"],
            "min_max_scaler": ["min max", "min-max", "normalize", "min-max scaling"],
            "robust_scaler": ["robust scaler", "robust scaling"],
            
            # Outlier detection
            "remove_outliers": ["remove outliers", "outlier removal", "eliminate outliers"],
            "isolation_forest": ["isolation forest", "anomaly detection"],
            "iqr_outliers": ["iqr", "interquartile", "quartile"],
            "zscore_outliers": ["z-score", "zscore", "standard score"],
            
            # Feature selection
            "feature_selection": ["feature selection", "select features", "remove features"],
            "variance_threshold": ["variance threshold", "low variance", "constant features"],
            "correlation_filter": ["correlation", "correlated features", "remove correlation"],
            
            # Data cleaning
            "remove_duplicates": ["remove duplicates", "duplicate removal", "drop duplicates"],
            "drop_columns": ["drop columns", "remove columns", "delete columns"],
            
            # Data transformation
            "log_transform": ["log transform", "logarithm", "log scale"],
            "power_transform": ["power transform", "yeo-johnson", "box-cox"],
            
            # Binning
            "binning": ["binning", "discretize", "bins", "bucket"],
            "equal_width": ["equal width", "uniform bins"],
            "equal_frequency": ["equal frequency", "quantile bins"]
        }
    
    def parse_prompt(self) -> List[Dict[str, Any]]:
        """
        Parse the prompt and return a list of preprocessing steps
        
        Returns:
            List of dictionaries containing preprocessing actions
        """
        steps = []
        
        # Check for each preprocessing category
        for category, keywords in self.keyword_mappings.items():
            if self._contains_any_keyword(keywords):
                step = self._create_step(category)
                if step:
                    steps.append(step)
        
        # If no specific steps found, add default preprocessing
        if not steps:
            steps = self._get_default_steps()
        
        return steps
    
    def _contains_any_keyword(self, keywords: List[str]) -> bool:
        """Check if prompt contains any of the specified keywords"""
        return any(keyword in self.prompt for keyword in keywords)
    
    def _create_step(self, category: str) -> Dict[str, Any]:
        """Create a preprocessing step based on category"""
        step_map = {
            "missing_values": {
                "action": "handle_missing_values",
                "method": "median",  # default
                "description": "Handle missing values using imputation"
            },
            "fill_mean": {
                "action": "handle_missing_values",
                "method": "mean",
                "description": "Fill missing values with mean"
            },
            "fill_median": {
                "action": "handle_missing_values",
                "method": "median",
                "description": "Fill missing values with median"
            },
            "fill_mode": {
                "action": "handle_missing_values",
                "method": "mode",
                "description": "Fill missing values with mode"
            },
            "fill_constant": {
                "action": "handle_missing_values",
                "method": "constant",
                "value": self._extract_constant_value(),
                "description": "Fill missing values with constant"
            },
            "drop_missing": {
                "action": "drop_missing_values",
                "description": "Drop rows with missing values"
            },
            "encode_categorical": {
                "action": "encode_categorical",
                "method": "onehot",  # default
                "description": "Encode categorical variables"
            },
            "one_hot": {
                "action": "encode_categorical",
                "method": "onehot",
                "description": "Apply one-hot encoding to categorical variables"
            },
            "label_encode": {
                "action": "encode_categorical",
                "method": "label",
                "description": "Apply label encoding to categorical variables"
            },
            "scale_features": {
                "action": "scale_features",
                "method": "standard",  # default
                "description": "Scale numerical features"
            },
            "standard_scaler": {
                "action": "scale_features",
                "method": "standard",
                "description": "Apply standard scaling to numerical features"
            },
            "min_max_scaler": {
                "action": "scale_features",
                "method": "minmax",
                "description": "Apply min-max scaling to numerical features"
            },
            "robust_scaler": {
                "action": "scale_features",
                "method": "robust",
                "description": "Apply robust scaling to numerical features"
            },
            "remove_outliers": {
                "action": "remove_outliers",
                "method": "isolation_forest",  # default
                "description": "Remove outliers from the dataset"
            },
            "isolation_forest": {
                "action": "remove_outliers",
                "method": "isolation_forest",
                "description": "Remove outliers using Isolation Forest"
            },
            "iqr_outliers": {
                "action": "remove_outliers",
                "method": "iqr",
                "description": "Remove outliers using IQR method"
            },
            "zscore_outliers": {
                "action": "remove_outliers",
                "method": "zscore",
                "description": "Remove outliers using Z-score method"
            },
            "feature_selection": {
                "action": "feature_selection",
                "method": "variance_threshold",  # default
                "description": "Perform feature selection"
            },
            "variance_threshold": {
                "action": "feature_selection",
                "method": "variance_threshold",
                "threshold": 0.01,
                "description": "Remove low variance features"
            },
            "correlation_filter": {
                "action": "feature_selection",
                "method": "correlation",
                "threshold": 0.95,
                "description": "Remove highly correlated features"
            },
            "remove_duplicates": {
                "action": "remove_duplicates",
                "description": "Remove duplicate rows"
            },
            "drop_columns": {
                "action": "drop_columns",
                "columns": self._extract_columns_to_drop(),
                "description": "Drop specified columns"
            },
            "log_transform": {
                "action": "transform_features",
                "method": "log",
                "description": "Apply log transformation to features"
            },
            "power_transform": {
                "action": "transform_features",
                "method": "power",
                "description": "Apply power transformation to features"
            },
            "binning": {
                "action": "bin_features",
                "method": "equal_width",  # default
                "description": "Apply binning to continuous features"
            },
            "equal_width": {
                "action": "bin_features",
                "method": "equal_width",
                "description": "Apply equal-width binning"
            },
            "equal_frequency": {
                "action": "bin_features",
                "method": "equal_frequency",
                "description": "Apply equal-frequency binning"
            }
        }
        
        return step_map.get(category, None)
    
    def _extract_constant_value(self):
        """Extract constant value for filling missing values"""
        # Look for patterns like "fill with 0", "fill with -1", etc.
        patterns = [
            r"fill with (-?\d+\.?\d*)",
            r"replace with (-?\d+\.?\d*)",
            r"constant (-?\d+\.?\d*)"
        ]
        
        for pattern in patterns:
            match = re.search(pattern, self.prompt)
            if match:
                try:
                    return float(match.group(1))
                except ValueError:
                    continue
        
        return 0  # default constant value
    
    def _extract_columns_to_drop(self):
        """Extract column names to drop from the prompt"""
        # This is a simplified implementation
        # In practice, you might want more sophisticated column name extraction
        words = self.prompt.split()
        columns_to_drop = []
        
        # Look for patterns like "drop column_name", "remove column_name"
        for i, word in enumerate(words):
            if word in ["drop", "remove", "delete"] and i + 1 < len(words):
                potential_column = words[i + 1].strip(",.")
                if potential_column not in ["columns", "features", "variables"]:
                    columns_to_drop.append(potential_column)
        
        return columns_to_drop if columns_to_drop else None
    
    def _get_default_steps(self) -> List[Dict[str, Any]]:
        """Get default preprocessing steps when no specific instructions found"""
        return [
            {
                "action": "handle_missing_values",
                "method": "median",
                "description": "Handle missing values using median imputation"
            },
            {
                "action": "encode_categorical",
                "method": "onehot",
                "description": "Encode categorical variables using one-hot encoding"
            },
            {
                "action": "scale_features",
                "method": "standard",
                "description": "Scale numerical features using standard scaling"
            },
            {
                "action": "remove_duplicates",
                "description": "Remove duplicate rows"
            }
        ]
    
    def get_parsed_info(self) -> Dict[str, Any]:
        """
        Get detailed information about the parsed prompt
        
        Returns:
            Dict containing parsing results and metadata
        """
        steps = self.parse_prompt()
        
        return {
            "original_prompt": self.prompt,
            "detected_steps": steps,
            "step_count": len(steps),
            "categories_detected": list(set(step["action"] for step in steps))
        }
