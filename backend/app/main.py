from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import os
import shutil
from pathlib import Path
import pandas as pd
import numpy as np

from api.upload import router as upload_router
from services.dataset_analyzer import DatasetAnalyzer
from services.prompt_parser import PromptParser
from services.preprocessing_engine import PreprocessingEngine
from services.feature_engineering import FeatureEngineering
from pipelines.pipeline_builder import PipelineBuilder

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

app = FastAPI(title="PromptPrepML API", version="1.0.0")

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # React frontend
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(upload_router, prefix="/api")

# Create necessary directories
os.makedirs("uploads", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

@app.get("/")
async def root():
    return {"message": "PromptPrepML API is running"}

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

@app.post("/process-pipeline")
async def process_pipeline(file: UploadFile = File(...), prompt: str = ""):
    """
    Process dataset through the ML preprocessing pipeline
    
    This endpoint performs:
    1. Dataset upload and analysis
    2. EDA report generation
    3. Intelligent preprocessing
    4. Feature engineering
    5. Pipeline generation
    6. Train/test split
    7. ML-ready dataset output
    """
    try:
        # Save uploaded file
        file_path = f"uploads/{file.filename}"
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Initialize components
        analyzer = DatasetAnalyzer(file_path)
        parser = PromptParser(prompt)
        preprocessor = PreprocessingEngine()
        feature_engineer = FeatureEngineering()
        pipeline_builder = PipelineBuilder()
        
        # Step 1: Analyze dataset
        dataset_info = analyzer.analyze()
        eda_report_path = analyzer.generate_eda_report()
        
        # Step 2: Parse prompt to get preprocessing steps
        preprocessing_steps = parser.parse_prompt()
        
        # Step 3: Load data for preprocessing
        import pandas as pd
        df = pd.read_csv(file_path)
        
        # Step 4: Apply intelligent preprocessing
        processed_df, preprocessing_info = preprocessor.process(df)
        
        # Step 5: Apply feature engineering
        final_df = feature_engineer.engineer(processed_df)
        
        # Step 6: Build and save pipeline
        pipeline = preprocessing_info.get('pipeline')
        if pipeline:
            pipeline_path = "outputs/pipeline.pkl"
            import joblib
            joblib.dump(pipeline, pipeline_path)
        
        # Step 7: Split dataset using the new method
        train_df, test_df = preprocessor.split_data(final_df)
        
        # Save outputs
        processed_path = "outputs/processed_dataset.csv"
        train_path = "outputs/train.csv"
        test_path = "outputs/test.csv"
        
        final_df.to_csv(processed_path, index=False)
        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)
        
        # Convert preprocessing info to JSON-serializable format
        preprocessing_info_serializable = {}
        if preprocessing_info:
            for key, value in preprocessing_info.items():
                if key == 'pipeline':
                    # Skip the actual pipeline object
                    preprocessing_info_serializable[key] = 'Pipeline object created successfully'
                elif key == 'analysis':
                    # Convert analysis to be JSON-serializable
                    preprocessing_info_serializable[key] = {
                        k: v if isinstance(v, list) else str(v) 
                        for k, v in value.items()
                    }
                else:
                    preprocessing_info_serializable[key] = value
        
        return convert_numpy_types({
            "message": "Pipeline processed successfully",
            "dataset_info": dataset_info,
            "preprocessing_steps": preprocessing_steps,
            "preprocessing_info": preprocessing_info_serializable,
            "eda_report": f"/api/download/eda_report.html",
            "processed_dataset": f"/api/download/processed_dataset.csv",
            "train_dataset": f"/api/download/train.csv",
            "test_dataset": f"/api/download/test.csv",
            "pipeline": f"/api/download/pipeline.pkl"
        })
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing pipeline: {str(e)}")

@app.get("/api/download/{filename}")
async def download_file(filename: str):
    """
    Download generated files
    """
    file_path = f"outputs/{filename}"
    if os.path.exists(file_path):
        return FileResponse(file_path, filename=filename)
    else:
        # Check for EDA report
        eda_path = f"outputs/eda_report.html"
        if filename == "eda_report.html" and os.path.exists(eda_path):
            return FileResponse(eda_path, filename="eda_report.html")
        raise HTTPException(status_code=404, detail="File not found")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
