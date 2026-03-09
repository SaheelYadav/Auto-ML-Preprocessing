import pandas as pd
import numpy as np
from ydata_profiling import ProfileReport
import os
from typing import Dict, Any

class DatasetAnalyzer:
    """
    Analyzes datasets and generates EDA reports
    """
    
    def __init__(self, file_path: str):
        self.file_path = file_path
        self.df = None
        self._load_data()
    
    def _load_data(self):
        """Load the dataset"""
        try:
            self.df = pd.read_csv(self.file_path)
        except Exception as e:
            raise ValueError(f"Error loading dataset: {str(e)}")
    
    def analyze(self) -> Dict[str, Any]:
        """
        Perform comprehensive dataset analysis
        
        Returns:
            Dict containing dataset analysis results
        """
        if self.df is None:
            raise ValueError("Dataset not loaded")
        
        # Basic information
        n_rows, n_cols = self.df.shape
        columns = self.df.columns.tolist()
        
        # Column types
        numeric_columns = self.df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_columns = self.df.select_dtypes(include=['object', 'category']).columns.tolist()
        datetime_columns = self.df.select_dtypes(include=['datetime64']).columns.tolist()
        
        # Missing values analysis
        missing_values = self.df.isnull().sum()
        missing_percentage = (missing_values / len(self.df)) * 100
        
        # Duplicate analysis
        n_duplicates = self.df.duplicated().sum()
        duplicate_percentage = (n_duplicates / len(self.df)) * 100
        
        # Data quality metrics
        data_quality = {
            "total_cells": n_rows * n_cols,
            "missing_cells": missing_values.sum(),
            "missing_percentage": (missing_values.sum() / (n_rows * n_cols)) * 100,
            "duplicate_rows": n_duplicates,
            "duplicate_percentage": duplicate_percentage
        }
        
        # Column statistics
        column_stats = {}
        for col in columns:
            col_info = {
                "dtype": str(self.df[col].dtype),
                "non_null_count": self.df[col].count(),
                "null_count": self.df[col].isnull().sum(),
                "unique_count": self.df[col].nunique(),
                "memory_usage": self.df[col].memory_usage(deep=True)
            }
            
            if col in numeric_columns:
                col_info.update({
                    "mean": float(self.df[col].mean()) if not self.df[col].isnull().all() else None,
                    "std": float(self.df[col].std()) if not self.df[col].isnull().all() else None,
                    "min": float(self.df[col].min()) if not self.df[col].isnull().all() else None,
                    "max": float(self.df[col].max()) if not self.df[col].isnull().all() else None,
                    "quartiles": {
                        "25%": float(self.df[col].quantile(0.25)) if not self.df[col].isnull().all() else None,
                        "50%": float(self.df[col].quantile(0.50)) if not self.df[col].isnull().all() else None,
                        "75%": float(self.df[col].quantile(0.75)) if not self.df[col].isnull().all() else None
                    }
                })
            elif col in categorical_columns:
                col_info.update({
                    "most_frequent": str(self.df[col].mode().iloc[0]) if not self.df[col].isnull().all() else None,
                    "frequency": int(self.df[col].value_counts().iloc[0]) if not self.df[col].isnull().all() else None
                })
            
            column_stats[col] = col_info
        
        return {
            "basic_info": {
                "shape": (n_rows, n_cols),
                "columns": columns,
                "numeric_columns": numeric_columns,
                "categorical_columns": categorical_columns,
                "datetime_columns": datetime_columns
            },
            "missing_values": {
                "counts": missing_values.to_dict(),
                "percentages": missing_percentage.to_dict()
            },
            "duplicates": {
                "count": n_duplicates,
                "percentage": duplicate_percentage
            },
            "data_quality": data_quality,
            "column_statistics": column_stats
        }
    
    def generate_eda_report(self, output_path: str = "outputs/eda_report.html") -> str:
        """
        Generate comprehensive EDA report using ydata-profiling
        
        Args:
            output_path: Path to save the EDA report
            
        Returns:
            Path to the generated report
        """
        if self.df is None:
            raise ValueError("Dataset not loaded")
        
        # Create output directory if it doesn't exist
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Generate profile report with minimal settings to avoid conflicts
        try:
            profile = ProfileReport(
                self.df,
                title="Dataset EDA Report",
                explorative=True,
                samples={"head": 10, "tail": 10},
                correlations={"auto": {"calculate": True}},
                missing={"analyze": True},
                minimal=True  # Use minimal settings to avoid validation errors
            )
        except Exception:
            # Fallback to basic profile
            profile = ProfileReport(
                self.df,
                title="Dataset EDA Report",
                minimal=True
            )
        
        # Save report
        profile.to_file(output_path)
        
        return output_path
    
    def get_data_summary(self) -> Dict[str, Any]:
        """
        Get a quick summary of the dataset
        
        Returns:
            Dict containing basic dataset summary
        """
        if self.df is None:
            raise ValueError("Dataset not loaded")
        
        return {
            "shape": self.df.shape,
            "columns": self.df.columns.tolist(),
            "dtypes": {col: str(dtype) for col, dtype in self.df.dtypes.items()},
            "memory_usage": self.df.memory_usage(deep=True).sum(),
            "missing_values": self.df.isnull().sum().to_dict(),
            "duplicates": self.df.duplicated().sum()
        }
