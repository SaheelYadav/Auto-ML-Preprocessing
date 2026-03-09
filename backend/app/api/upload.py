from fastapi import APIRouter, File, UploadFile, HTTPException
import pandas as pd
import numpy as np
import os
import shutil
import json

router = APIRouter()

def convert_numpy_types(obj):
    """Convert numpy types to native Python types for JSON serialization"""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    else:
        return obj

@router.post("/upload-dataset")
async def upload_dataset(file: UploadFile = File(...)):
    """
    Upload a CSV dataset and return basic information
    """
    # Validate file type
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="Only CSV files are allowed")
    
    # Save uploaded file
    file_path = f"uploads/{file.filename}"
    os.makedirs("uploads", exist_ok=True)
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    try:
        # Read and analyze the dataset
        df = pd.read_csv(file_path)
        
        # Get basic info
        preview = df.head().to_dict('records')
        columns = df.columns.tolist()
        dtypes = df.dtypes.to_dict()
        
        # Convert dtypes to strings for JSON serialization
        dtypes_str = {col: str(dtype) for col, dtype in dtypes.items()}
        
        dataset_info = {
            "filename": file.filename,
            "shape": df.shape,
            "columns": columns,
            "dtypes": dtypes_str,
            "preview": convert_numpy_types(preview),
            "missing_values": convert_numpy_types(df.isnull().sum().to_dict()),
            "duplicates": int(df.duplicated().sum())
        }
        
        return {
            "message": "Dataset uploaded successfully",
            "dataset_info": dataset_info
        }
        
    except Exception as e:
        # Clean up file if there's an error
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(status_code=400, detail=f"Error reading CSV file: {str(e)}")
