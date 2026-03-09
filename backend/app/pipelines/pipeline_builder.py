from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, OneHotEncoder, LabelEncoder
from sklearn.ensemble import IsolationForest
from sklearn.feature_selection import VarianceThreshold
import joblib
import pandas as pd
import numpy as np
from typing import Dict, Any, List
import warnings
warnings.filterwarnings('ignore')

class PipelineBuilder:
    """
    Builds and manages scikit-learn pipelines for ML preprocessing
    """
    
    def __init__(self):
        self.pipeline = None
        self.pipeline_steps = []
        self.column_transformer = None
    
    def build_pipeline(self, transformers: Dict[str, Any]) -> Pipeline:
        """
        Build a scikit-learn pipeline from the transformers dictionary
        
        Args:
            transformers: Dictionary of fitted transformers from preprocessing engine
            
        Returns:
            Configured scikit-learn Pipeline
        """
        steps = []
        
        # Step 1: Handle missing values
        if "numeric_imputer_median" in transformers or "numeric_imputer_mean" in transformers:
            if "numeric_imputer_median" in transformers:
                steps.append(("imputer", transformers["numeric_imputer_median"]))
            else:
                steps.append(("imputer", transformers["numeric_imputer_mean"]))
        
        # Step 2: Feature encoding and scaling
        preprocessing_steps = []
        
        # Numeric preprocessing
        numeric_transformer_steps = []
        
        # Add scaler if available
        for key, transformer in transformers.items():
            if "scaler" in key:
                numeric_transformer_steps.append(("scaler", transformer))
                break
        
        # Add variance threshold if available
        if "variance_threshold" in transformers:
            numeric_transformer_steps.append(("variance_threshold", transformers["variance_threshold"]))
        
        # Categorical preprocessing
        categorical_transformer_steps = []
        
        # Add one-hot encoder if available
        if "onehot_encoder" in transformers:
            categorical_transformer_steps.append(("onehot", transformers["onehot_encoder"]))
        
        # Create column transformer if we have preprocessing steps
        if numeric_transformer_steps or categorical_transformer_steps:
            # Note: In a real implementation, you'd need to track column names
            # For now, we'll create a generic column transformer
            transformers_list = []
            
            if numeric_transformer_steps:
                transformers_list.append(("numeric", Pipeline(numeric_transformer_steps), "numeric"))
            
            if categorical_transformer_steps:
                transformers_list.append(("categorical", Pipeline(categorical_transformer_steps), "categorical"))
            
            # Create a placeholder column transformer
            # In practice, you'd need actual column names here
            self.column_transformer = ColumnTransformer(
                transformers=transformers_list,
                remainder="passthrough"
            )
            steps.append(("preprocessor", self.column_transformer))
        
        # Build the pipeline
        self.pipeline = Pipeline(steps=steps)
        self.pipeline_steps = steps
        
        return self.pipeline
    
    def build_custom_pipeline(self, preprocessing_steps: List[Dict[str, Any]], 
                            numeric_columns: List[str], 
                            categorical_columns: List[str]) -> Pipeline:
        """
        Build a custom pipeline based on preprocessing steps and column types
        
        Args:
            preprocessing_steps: List of preprocessing steps
            numeric_columns: List of numeric column names
            categorical_columns: List of categorical column names
            
        Returns:
            Configured scikit-learn Pipeline
        """
        steps = []
        
        # Build transformers for each step
        transformers_list = []
        
        for step in preprocessing_steps:
            action = step.get("action")
            
            if action == "handle_missing_values":
                # Add imputer
                method = step.get("method", "median")
                if method == "mean":
                    imputer = SimpleImputer(strategy='mean')
                elif method == "median":
                    imputer = SimpleImputer(strategy='median')
                elif method == "mode":
                    imputer = SimpleImputer(strategy='most_frequent')
                else:
                    imputer = SimpleImputer(strategy='median')
                
                if numeric_columns:
                    transformers_list.append(
                        ("numeric_imputer", imputer, numeric_columns)
                    )
                
                if categorical_columns:
                    cat_imputer = SimpleImputer(strategy='most_frequent')
                    transformers_list.append(
                        ("categorical_imputer", cat_imputer, categorical_columns)
                    )
            
            elif action == "encode_categorical":
                # Add encoder
                method = step.get("method", "onehot")
                if method == "onehot" and categorical_columns:
                    encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
                    transformers_list.append(
                        ("categorical_encoder", encoder, categorical_columns)
                    )
                elif method == "label" and categorical_columns:
                    # Label encoding needs to be handled differently
                    pass  # Skip for column transformer
            
            elif action == "scale_features":
                # Add scaler
                method = step.get("method", "standard")
                if method == "standard":
                    scaler = StandardScaler()
                elif method == "minmax":
                    scaler = MinMaxScaler()
                elif method == "robust":
                    scaler = RobustScaler()
                else:
                    scaler = StandardScaler()
                
                if numeric_columns:
                    transformers_list.append(
                        ("scaler", scaler, numeric_columns)
                    )
        
        # Create column transformer if we have transformers
        if transformers_list:
            preprocessor = ColumnTransformer(
                transformers=transformers_list,
                remainder="passthrough"
            )
            steps.append(("preprocessor", preprocessor))
        
        # Build pipeline
        self.pipeline = Pipeline(steps=steps)
        self.pipeline_steps = steps
        
        return self.pipeline
    
    def save_pipeline(self, pipeline: Pipeline, file_path: str) -> str:
        """
        Save the pipeline to disk
        
        Args:
            pipeline: The pipeline to save
            file_path: Path to save the pipeline
            
        Returns:
            Path where pipeline was saved
        """
        try:
            joblib.dump(pipeline, file_path)
            return file_path
        except Exception as e:
            raise ValueError(f"Error saving pipeline: {str(e)}")
    
    def load_pipeline(self, file_path: str) -> Pipeline:
        """
        Load a pipeline from disk
        
        Args:
            file_path: Path to the saved pipeline
            
        Returns:
            Loaded pipeline
        """
        try:
            pipeline = joblib.load(file_path)
            self.pipeline = pipeline
            return pipeline
        except Exception as e:
            raise ValueError(f"Error loading pipeline: {str(e)}")
    
    def get_pipeline_info(self) -> Dict[str, Any]:
        """
        Get information about the current pipeline
        
        Returns:
            Dictionary containing pipeline information
        """
        if self.pipeline is None:
            return {"error": "No pipeline built yet"}
        
        info = {
            "pipeline_type": type(self.pipeline).__name__,
            "n_steps": len(self.pipeline.steps),
            "steps": []
        }
        
        for name, transformer in self.pipeline.steps:
            step_info = {
                "name": name,
                "type": type(transformer).__name__,
                "parameters": {}
            }
            
            # Get parameters if available
            if hasattr(transformer, 'get_params'):
                try:
                    params = transformer.get_params()
                    # Filter out complex objects for cleaner display
                    filtered_params = {}
                    for key, value in params.items():
                        if not callable(value) and not hasattr(value, '__call__'):
                            filtered_params[key] = str(value)
                    step_info["parameters"] = filtered_params
                except:
                    step_info["parameters"] = "Unable to retrieve"
            
            info["steps"].append(step_info)
        
        return info
    
    def transform_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply the pipeline to transform data
        
        Args:
            data: Input DataFrame to transform
            
        Returns:
            Transformed DataFrame
        """
        if self.pipeline is None:
            raise ValueError("No pipeline built yet")
        
        try:
            transformed = self.pipeline.transform(data)
            
            # Convert back to DataFrame if possible
            if hasattr(transformed, 'toarray'):
                transformed = transformed.toarray()
            
            # Get feature names if possible
            if hasattr(self.pipeline, 'get_feature_names_out'):
                try:
                    feature_names = self.pipeline.get_feature_names_out()
                    return pd.DataFrame(transformed, columns=feature_names, index=data.index)
                except:
                    pass
            
            # Fallback: create generic column names
            if len(transformed.shape) == 2:
                columns = [f"feature_{i}" for i in range(transformed.shape[1])]
                return pd.DataFrame(transformed, columns=columns, index=data.index)
            else:
                return pd.DataFrame(transformed, index=data.index)
                
        except Exception as e:
            raise ValueError(f"Error transforming data: {str(e)}")
    
    def create_pipeline_from_config(self, config: Dict[str, Any]) -> Pipeline:
        """
        Create a pipeline from a configuration dictionary
        
        Args:
            config: Configuration dictionary with pipeline specifications
            
        Returns:
            Configured pipeline
        """
        steps = []
        
        for step_config in config.get("steps", []):
            step_name = step_config.get("name")
            step_type = step_config.get("type")
            step_params = step_config.get("parameters", {})
            
            # Create transformer based on type
            if step_type == "SimpleImputer":
                transformer = SimpleImputer(**step_params)
            elif step_type == "StandardScaler":
                transformer = StandardScaler(**step_params)
            elif step_type == "MinMaxScaler":
                transformer = MinMaxScaler(**step_params)
            elif step_type == "OneHotEncoder":
                transformer = OneHotEncoder(**step_params)
            elif step_type == "VarianceThreshold":
                transformer = VarianceThreshold(**step_params)
            else:
                continue  # Skip unknown transformer types
            
            steps.append((step_name, transformer))
        
        self.pipeline = Pipeline(steps=steps)
        self.pipeline_steps = steps
        
        return self.pipeline
    
    def export_pipeline_config(self) -> Dict[str, Any]:
        """
        Export the current pipeline configuration
        
        Returns:
            Dictionary representing the pipeline configuration
        """
        if self.pipeline is None:
            return {"error": "No pipeline built yet"}
        
        config = {
            "pipeline_type": "sklearn.Pipeline",
            "steps": []
        }
        
        for name, transformer in self.pipeline.steps:
            step_config = {
                "name": name,
                "type": type(transformer).__name__,
                "parameters": {}
            }
            
            if hasattr(transformer, 'get_params'):
                try:
                    params = transformer.get_params()
                    # Filter parameters for export
                    export_params = {}
                    for key, value in params.items():
                        if not key.endswith('_') and not callable(value):
                            if isinstance(value, (str, int, float, bool, list, dict)):
                                export_params[key] = value
                            else:
                                export_params[key] = str(type(value).__name__)
                    step_config["parameters"] = export_params
                except:
                    pass
            
            config["steps"].append(step_config)
        
        return config
