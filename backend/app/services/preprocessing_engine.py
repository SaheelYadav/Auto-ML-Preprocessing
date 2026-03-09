import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_selection import VarianceThreshold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from typing import List, Dict, Any, Tuple, Set
import re
import warnings
import logging
warnings.filterwarnings('ignore')

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PreprocessingEngine:
    """
    Intelligent ML preprocessing engine with smart column detection
    """
    
    def __init__(self):
        self.transformers = {}
        self.fitted_transformers = {}
        self.column_analysis = {}
        self.preprocessing_pipeline = None
    
    def analyze_columns(self, df: pd.DataFrame) -> Dict[str, Dict]:
        """
        Intelligently classify columns by type and characteristics
        
        Args:
            df: Input DataFrame
            
        Returns:
            Dictionary with column classifications
        """
        logger.info("🔍 Analyzing columns...")
        
        analysis = {
            'identifiers': [],
            'dates': [],
            'text_features': [],
            'categorical_low_cardinality': [],
            'categorical_high_cardinality': [],
            'numeric': [],
            'dropped': []
        }
        
        total_rows = len(df)
        
        for col in df.columns:
            col_lower = col.lower().strip()
            unique_count = df[col].nunique()
            unique_ratio = unique_count / total_rows
            
            logger.info(f"  📊 {col}: {df[col].dtype}, {unique_count} unique values ({unique_ratio:.2%})")
            
            # 1. IDENTIFIER DETECTION
            is_identifier = (
                any(keyword in col_lower for keyword in ['id', 'index', 'uuid', 'key']) and
                (unique_ratio > 0.8 or  # Almost all values unique AND has id keyword
                 (df[col].dtype == 'object' and 
                  df[col].str.match(r'^[A-Za-z0-9]{8,}$').fillna(False).mean() > 0.8))  # Random strings
            )
            
            if is_identifier:
                analysis['identifiers'].append(col)
                logger.info(f"    ✅ Detected as IDENTIFIER")
                continue
            
            # 2. DATE DETECTION
            is_date_column = (
                df[col].dtype == 'object' and
                any(keyword in col_lower for keyword in ['date', 'time', 'created', 'updated', 'subscription'])
            )
            
            if is_date_column:
                # Try to parse as datetime
                try:
                    pd.to_datetime(df[col].dropna().head(10))
                    analysis['dates'].append(col)
                    logger.info(f"    ✅ Detected as DATE")
                    continue
                except:
                    pass
            elif df[col].dtype == 'object':
                # Also try date detection for other object columns
                try:
                    pd.to_datetime(df[col].dropna().head(10))
                    analysis['dates'].append(col)
                    logger.info(f"    ✅ Detected as DATE")
                    continue
                except:
                    pass
            
            # 3. TEXT FEATURE DETECTION
            text_keywords = ['name', 'email', 'phone', 'website', 'address', 'description']
            if (df[col].dtype == 'object' and 
                any(keyword in col_lower for keyword in text_keywords)):
                analysis['text_features'].append(col)
                logger.info(f"    ✅ Detected as TEXT FEATURE")
                continue
            
            # 4. CATEGORICAL vs NUMERIC
            if df[col].dtype == 'object':
                if unique_count <= 20 and unique_ratio <= 0.5:
                    analysis['categorical_low_cardinality'].append(col)
                    logger.info(f"    ✅ Detected as LOW CARDINALITY CATEGORICAL")
                else:
                    analysis['categorical_high_cardinality'].append(col)
                    logger.info(f"    ✅ Detected as HIGH CARDINALITY CATEGORICAL")
            else:
                analysis['numeric'].append(col)
                logger.info(f"    ✅ Detected as NUMERIC")
        
        # Log summary
        logger.info("\n📋 Column Analysis Summary:")
        logger.info(f"  🎯 Identifiers: {len(analysis['identifiers'])}")
        logger.info(f"  📅 Dates: {len(analysis['dates'])}")
        logger.info(f"  📝 Text features: {len(analysis['text_features'])}")
        logger.info(f"  🏷️  Low cardinality categorical: {len(analysis['categorical_low_cardinality'])}")
        logger.info(f"  🎲 High cardinality categorical: {len(analysis['categorical_high_cardinality'])}")
        logger.info(f"  🔢 Numeric: {len(analysis['numeric'])}")
        
        self.column_analysis = analysis
        return analysis
    
    def extract_date_features(self, df: pd.DataFrame, date_columns: List[str]) -> pd.DataFrame:
        """
        Extract useful features from date columns
        
        Args:
            df: Input DataFrame
            date_columns: List of date column names
            
        Returns:
            DataFrame with extracted date features
        """
        logger.info("📅 Extracting date features...")
        
        df_processed = df.copy()
        
        for col in date_columns:
            try:
                # Convert to datetime
                date_series = pd.to_datetime(df_processed[col])
                
                # Extract features
                base_name = col.lower().replace(' ', '_').replace('-', '_')
                df_processed[f'{base_name}_year'] = date_series.dt.year
                df_processed[f'{base_name}_month'] = date_series.dt.month
                df_processed[f'{base_name}_day'] = date_series.dt.day
                df_processed[f'{base_name}_weekday'] = date_series.dt.weekday
                
                logger.info(f"  ✅ Extracted features from {col}: year, month, day, weekday")
                
                # Drop original date column
                df_processed.drop(col, axis=1, inplace=True)
                
            except Exception as e:
                logger.warning(f"  ⚠️  Could not process date column {col}: {e}")
        
        return df_processed
    
    def create_preprocessing_pipeline(self, analysis: Dict) -> Pipeline:
        """
        Create intelligent preprocessing pipeline based on column analysis
        
        Args:
            analysis: Column analysis dictionary
            
        Returns:
            Scikit-learn Pipeline
        """
        logger.info("🔧 Creating preprocessing pipeline...")
        
        transformers = []
        
        # Numeric columns processing
        if analysis['numeric']:
            numeric_transformer = Pipeline([
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', StandardScaler())
            ])
            transformers.append(('numeric', numeric_transformer, analysis['numeric']))
            logger.info(f"  ✅ Added numeric processing for: {analysis['numeric']}")
        
        # Low cardinality categorical processing
        if analysis['categorical_low_cardinality']:
            categorical_transformer = Pipeline([
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('encoder', OneHotEncoder(drop='first', sparse_output=False))
            ])
            transformers.append(('categorical', categorical_transformer, analysis['categorical_low_cardinality']))
            logger.info(f"  ✅ Added categorical encoding for: {analysis['categorical_low_cardinality']}")
        
        # Create column transformer
        if transformers:
            preprocessor = ColumnTransformer(
                transformers=transformers,
                remainder='drop'  # Drop any columns not explicitly handled
            )
            
            # Full pipeline
            pipeline = Pipeline([
                ('preprocessing', preprocessor),
                ('feature_selector', VarianceThreshold(threshold=0.01))
            ])
            
            logger.info("  ✅ Created complete preprocessing pipeline")
            return pipeline
        else:
            logger.warning("  ⚠️  No columns to process")
            return None
    
    def process(self, df: pd.DataFrame, preprocessing_steps: List[Dict[str, Any]] = None) -> Tuple[pd.DataFrame, Dict]:
        """
        Apply intelligent preprocessing to the dataset
        
        Args:
            df: Input DataFrame
            preprocessing_steps: List of preprocessing steps (ignored for intelligent processing)
            
        Returns:
            Tuple of (processed DataFrame, processing info)
        """
        logger.info("🚀 Starting intelligent preprocessing...")
        
        # Step 1: Analyze columns
        analysis = self.analyze_columns(df)
        
        # Step 2: Remove duplicates first
        initial_rows = len(df)
        df_clean = df.drop_duplicates()
        removed_duplicates = initial_rows - len(df_clean)
        if removed_duplicates > 0:
            logger.info(f"  🗑️  Removed {removed_duplicates} duplicate rows")
        
        # Step 3: Drop identifier and text columns
        columns_to_drop = analysis['identifiers'] + analysis['text_features'] + analysis['categorical_high_cardinality']
        
        if columns_to_drop:
            df_clean = df_clean.drop(columns=columns_to_drop, errors='ignore')
            logger.info(f"  🗑️  Dropped columns: {columns_to_drop}")
            analysis['dropped'] = columns_to_drop
        
        # Step 4: Extract date features
        if analysis['dates']:
            df_clean = self.extract_date_features(df_clean, analysis['dates'])
            # Update analysis after date extraction
            new_analysis = self.analyze_columns(df_clean)
            analysis.update(new_analysis)
        
        # Step 5: Create and fit preprocessing pipeline
        pipeline = self.create_preprocessing_pipeline(analysis)
        
        if pipeline is None:
            logger.warning("  ⚠️  No preprocessing pipeline created")
            return df_clean, {'pipeline': None, 'analysis': analysis}
        
        # Step 6: Fit pipeline and transform data
        try:
            # Separate features (all columns are features after dropping)
            processed_data = pipeline.fit_transform(df_clean)
            
            # Get feature names after transformation
            feature_names = []
            try:
                if hasattr(pipeline.named_steps['preprocessing'], 'get_feature_names_out'):
                    feature_names = pipeline.named_steps['preprocessing'].get_feature_names_out()
                else:
                    # Fallback: generate generic names
                    n_features = processed_data.shape[1]
                    feature_names = [f'feature_{i}' for i in range(n_features)]
            except Exception as e:
                # Final fallback: generate generic names
                n_features = processed_data.shape[1]
                feature_names = [f'feature_{i}' for i in range(n_features)]
                logger.warning(f"  ⚠️  Could not extract feature names: {e}")
            
            # Create processed DataFrame
            processed_df = pd.DataFrame(processed_data, columns=feature_names[:processed_data.shape[1]])
            
            logger.info(f"  ✅ Processed dataset shape: {processed_df.shape}")
            
            # Store pipeline
            self.preprocessing_pipeline = pipeline
            
            return processed_df, {
                'pipeline': pipeline,
                'analysis': analysis,
                'feature_names': feature_names,
                'original_shape': df.shape,
                'processed_shape': processed_df.shape,
                'duplicates_removed': removed_duplicates,
                'columns_dropped': columns_to_drop
            }
            
        except Exception as e:
            logger.error(f"  ❌ Error in preprocessing: {e}")
            raise
    
    def split_data(self, df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split dataset into train and test sets
        
        Args:
            df: Processed DataFrame
            test_size: Proportion of test data
            random_state: Random seed
            
        Returns:
            Tuple of (train_df, test_df)
        """
        logger.info(f"📊 Splitting data: {test_size*100}% test, {(1-test_size)*100}% train")
        
        train_df, test_df = train_test_split(df, test_size=test_size, random_state=random_state)
        
        logger.info(f"  ✅ Train set: {train_df.shape}")
        logger.info(f"  ✅ Test set: {test_df.shape}")
        
        return train_df, test_df
    
    def get_preprocessing_info(self) -> Dict[str, Any]:
        """
        Get information about the preprocessing performed
        
        Returns:
            Dictionary with preprocessing details
        """
        if not self.column_analysis:
            return {'status': 'No preprocessing performed'}
        
        info = {
            'column_analysis': self.column_analysis,
            'pipeline_created': self.preprocessing_pipeline is not None,
            'pipeline_steps': []
        }
        
        if self.preprocessing_pipeline:
            for name, step in self.preprocessing_pipeline.named_steps.items():
                info['pipeline_steps'].append({
                    'name': name,
                    'type': type(step).__name__,
                    'parameters': step.get_params() if hasattr(step, 'get_params') else {}
                })
        
        return info
