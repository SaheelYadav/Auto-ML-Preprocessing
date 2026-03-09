# PromptPrepML

**AI-Powered Machine Learning Data Preprocessing Assistant**

PromptPrepML automatically converts natural language prompts into machine learning data preprocessing pipelines. The system handles intelligent dataset analysis, automated preprocessing, and delivers ML-ready datasets for immediate model training.

## 🚀 Features

- **🧠 Intelligent Preprocessing**: Automatically detects and handles identifiers, high-cardinality features, dates, and text columns
- **📊 Automated EDA**: Generates comprehensive exploratory data analysis reports
- **🔧 Smart Feature Engineering**: Extracts meaningful features from dates and handles categorical encoding appropriately
- **⚙️ Reusable Pipelines**: Creates and saves scikit-learn pipelines for production use
- **📂 Clean Outputs**: Produces train/test splits and processed datasets ready for ML
- **🎯 ML-Ready Results**: Clean, standardized datasets optimized for clustering, classification, and regression

## 🏗️ Architecture

```
PromptPrepML/
├── backend/
│   ├── app/
│   │   ├── main.py                 # FastAPI application
│   │   ├── api/
│   │   │   └── upload.py          # Dataset upload endpoint
│   │   ├── services/
│   │   │   ├── dataset_analyzer.py    # EDA and analysis
│   │   │   ├── prompt_parser.py       # Natural language processing
│   │   │   ├── preprocessing_engine.py # Intelligent preprocessing
│   │   │   └── feature_engineering.py  # Feature engineering
│   │   └── pipelines/
│   │       └── pipeline_builder.py    # Pipeline construction
│   ├── requirements.txt
│   └── venv/
├── frontend_streamlit.py         # Streamlit frontend
├── uploads/                       # Input datasets
└── outputs/                       # Generated files
```

## 🔧 Core Components

### 1. **Dataset Analyzer** (`dataset_analyzer.py`)
- Comprehensive dataset analysis
- Missing value detection
- Data type identification
- Statistical summaries
- Interactive EDA report generation

### 2. **Prompt Parser** (`prompt_parser.py`)
- Natural language to preprocessing steps
- Intelligent action mapping
- Context-aware processing instructions

### 3. **Intelligent Preprocessing Engine** (`preprocessing_engine.py`)
- **Identifier Detection**: Automatically removes ID, Index, UUID columns
- **Date Feature Extraction**: Converts dates to year, month, day, weekday
- **Text Feature Handling**: Removes or processes text columns appropriately
- **Categorical Encoding**: Smart one-hot encoding for low-cardinality features
- **High Cardinality Handling**: Drops or frequency-encodes high-cardinality columns
- **Scaling**: StandardScaler for numeric features
- **Feature Selection**: VarianceThreshold for low-information features

### 4. **Feature Engineering** (`feature_engineering.py`)
- Advanced feature selection
- Feature importance analysis
- Feature creation and transformation

### 5. **Pipeline Builder** (`pipeline_builder.py`)
- Dynamic scikit-learn pipeline construction
- Reusable pipeline serialization
- Production-ready model artifacts

## 📋 Installation

### Prerequisites
- Python 3.8+
- pip

### Backend Setup

```bash
# Clone the repository
git clone <https://github.com/SaheelYadav/Auto-ML-Preprocessing>
cd PromptPrepML

# Create virtual environment
cd backend
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Start the backend server
python app/main.py
```

### Frontend Setup (Optional)

```bash
# Install frontend dependencies
pip install streamlit

# Run Streamlit frontend
streamlit run frontend_streamlit.py
```

## 🎯 Usage

### Using the API

1. **Start the backend server**:
   ```bash
   cd backend && venv\Scripts\activate && python app/main.py
   ```

2. **Upload and process dataset**:
   ```bash
   curl -X POST "http://localhost:8000/process-pipeline" \
        -F "file=@your_dataset.csv" \
        -F "prompt=Prepare this dataset for machine learning. Handle missing values, remove identifier columns, extract date features, encode categorical variables, and scale numeric features."
   ```

3. **Download processed files**:
   - `http://localhost:8000/api/download/processed_dataset.csv`
   - `http://localhost:8000/api/download/train.csv`
   - `http://localhost:8000/api/download/test.csv`
   - `http://localhost:8000/api/download/pipeline.pkl`
   - `http://localhost:8000/api/download/eda_report.html`

### Using the Streamlit Frontend

1. **Run the frontend**:
   ```bash
   streamlit run frontend_streamlit.py
   ```

2. **Upload your dataset** and provide a natural language prompt

3. **Download the processed results** directly from the interface

## 📊 Example

**Input Dataset**: 100 rows × 12 columns (Customer data with identifiers, dates, text, and categorical features)

**Natural Language Prompt**:
```
"Prepare this dataset for machine learning. Handle missing values, remove identifier columns, extract date features, encode categorical variables, and scale numeric features."
```

**Results**:
- ✅ **Identifiers Removed**: Index, Customer Id
- ✅ **Date Features Extracted**: year, month, day, weekday
- ✅ **Text Columns Dropped**: Names, phones, emails, websites
- ✅ **High Cardinality Dropped**: Company, City, Country
- ✅ **Clean Output**: 100 rows × 4 meaningful features
- ✅ **ML Ready**: Properly scaled and standardized

## 🧪 Testing

Run the verification script to test the system:

```bash
python final_verification.py
```

## 📦 Outputs

The system generates the following files in the `outputs/` directory:

- `processed_dataset.csv` - Fully processed dataset
- `train.csv` - Training set (80% of data)
- `test.csv` - Test set (20% of data)
- `pipeline.pkl` - Reusable preprocessing pipeline
- `eda_report.html` - Interactive EDA report

## 🎨 Supported Preprocessing Operations

- **Missing Value Handling**: Median imputation for numeric, most frequent for categorical
- **Identifier Removal**: Automatic detection and removal of ID columns
- **Date Feature Extraction**: Year, month, day, weekday extraction
- **Categorical Encoding**: One-hot encoding for low-cardinality features
- **Text Processing**: Removal of text-based features
- **Feature Scaling**: StandardScaler for numeric features
- **Feature Selection**: VarianceThreshold for low-variance features
- **Train/Test Split**: 80/20 split with random_state=42

## 🔍 Intelligent Features

### Smart Column Detection
- **Identifiers**: Columns with "id", "index", "uuid", "key" or high uniqueness
- **Dates**: Automatic datetime detection and feature extraction
- **Text**: Name, email, phone, website detection
- **High Cardinality**: Features with >50% unique values get special handling

### Dimensionality Management
- Prevents one-hot encoding explosion
- Drops unnecessary high-cardinality features
- Maintains meaningful feature set for ML

## 🚀 Production Ready

- **Reusable Pipelines**: Save and load preprocessing pipelines
- **Consistent Processing**: Same preprocessing applied to new data
- **ML-Ready Output**: Clean, standardized datasets
- **Error Handling**: Robust error handling and logging
- **JSON Serialization**: Proper API response formatting

## 🛠️ Tech Stack

- **Backend**: Python, FastAPI, pandas, scikit-learn
- **Frontend**: Streamlit (Python-based)
- **EDA**: ydata-profiling
- **Serialization**: joblib for pipelines
- **Testing**: Built-in verification scripts

## 📈 Performance

- **Processing Time**: ~2-5 seconds for typical datasets (100-10k rows)
- **Memory Usage**: Optimized for datasets up to 100k rows
- **Scalability**: Designed for batch processing and ML workflows

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📝 License

This project is licensed under the MIT License.

## 🔮 Future Improvements

- [ ] Support for more preprocessing techniques
- [ ] Advanced feature selection methods
- [ ] Integration with popular ML frameworks
- [ ] Web-based frontend
- [ ] Batch processing capabilities
- [ ] Custom preprocessing templates

---

**PromptPrepML** - Transform your data preparation workflow with AI-powered automation! 🚀
