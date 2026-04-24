# 🏡 Housing Price Prediction using Advanced Machine Learning

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-orange.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

A comprehensive machine learning project that predicts housing prices using multiple regression models with advanced feature engineering, outlier handling, and hyperparameter tuning. Achieved **99.74% R² accuracy** on test data using Random Forest Regressor.

---

## 📋 Table of Contents
- [About the Project](#about-the-project)
- [Dataset](#dataset)
- [Key Features](#key-features)
- [Technologies Used](#technologies-used)
- [Project Workflow](#project-workflow)
- [Installation](#installation)
- [Usage](#usage)
- [Model Performance](#model-performance)
- [Results & Visualizations](#results--visualizations)
- [Project Structure](#project-structure)
- [Future Improvements](#future-improvements)
- [Contributing](#contributing)
- [License](#license)

---

## 🎯 About the Project

This project implements an end-to-end machine learning pipeline for predicting housing prices based on various property features. The system employs advanced techniques including:

- **Outlier Detection & Removal** using IQR method
- **Feature Engineering** (total area, price per sqft)
- **Feature Selection** using Correlation Analysis & Mutual Information
- **Multiple Model Comparison** (Linear Regression, Ridge, Lasso, Random Forest)
- **Hyperparameter Tuning** with GridSearchCV
- **Cross-Validation** for robust model evaluation
- **Log Transformation** of target variable for better distribution

The final model achieves **99.74% R² score** on unseen test data, demonstrating exceptional predictive performance.

---

## 📊 Dataset

**Dataset:** Housing_Dataset.csv  
**Source:** `./dataset/Housing_Dataset.csv`

### Dataset Characteristics:
- **Total Samples:** 4,140 properties
- **Features:** 18 columns (after preprocessing: 6 selected features)
- **Target Variable:** `price` (house sale price)

### Key Features:
| Feature | Description |
|---------|-------------|
| `price` | Sale price of the house (target variable) |
| `bedrooms` | Number of bedrooms |
| `bathrooms` | Number of bathrooms |
| `sqft_living` | Square footage of living area |
| `sqft_lot` | Square footage of lot |
| `floors` | Number of floors |
| `waterfront` | Whether property has waterfront view |
| `view` | Quality of view |
| `condition` | Condition of the house |
| `sqft_above` | Square footage above ground |
| `sqft_basement` | Square footage of basement |
| `yr_built` | Year the house was built |
| `yr_renovated` | Year of last renovation |
| `city` | City location |

**Data Quality:**
- ✅ No missing values
- ✅ No duplicate records

---

## ✨ Key Features

### 1. **Data Preprocessing**
- Outlier removal using IQR (Interquartile Range) method
- Log transformation of target variable for normality
- RobustScaler for feature scaling (robust to outliers)

### 2. **Feature Engineering**
- `total_area` = sqft_living + sqft_above + sqft_basement
- `price_per_sqft` = price / sqft_living
- One-hot encoding for categorical variable (city)

### 3. **Feature Selection**
- **Correlation-based selection** (threshold > 0.1)
- **Mutual Information Regression** (top 10 features)
- **Combined approach** (intersection of both methods)

**Final Selected Features:**
- floors
- total_area
- sqft_living
- sqft_above
- bathrooms
- price_per_sqft

### 4. **Model Training**
Trained and compared 4 regression models:
- Linear Regression with Polynomial Features
- Ridge Regression with Polynomial Features
- Lasso Regression with Polynomial Features
- Random Forest Regressor

### 5. **Hyperparameter Tuning**
- GridSearchCV with 5-Fold Cross-Validation
- Optimized for R² score

---

## 🛠️ Technologies Used

### Core Libraries:
- **Python 3.x**
- **pandas** - Data manipulation
- **numpy** - Numerical computations
- **matplotlib** - Data visualization
- **seaborn** - Statistical visualizations

### Machine Learning:
- **scikit-learn** - ML models and preprocessing
  - Linear Regression, Ridge, Lasso, Random Forest
  - RobustScaler, PolynomialFeatures
  - GridSearchCV, KFold Cross-Validation
  - Feature selection (mutual_info_regression, SelectKBest)
  - Metrics (MAE, RMSE, R²)

### Model Persistence:
- **pickle** - Model serialization

---

## 🔄 Project Workflow

```
1. Data Loading
   ↓
2. Exploratory Data Analysis (EDA)
   ├── Data overview
   ├── Missing values check
   ├── Duplicate detection
   ├── Distribution analysis
   └── Correlation analysis
   ↓
3. Data Preprocessing
   ├── Outlier detection (boxplots)
   ├── Outlier removal (IQR method)
   └── Feature engineering
   ↓
4. Feature Selection
   ├── Drop irrelevant columns
   ├── One-hot encoding
   ├── Log transformation
   ├── Correlation-based selection
   ├── Mutual information selection
   └── Combined feature set
   ↓
5. Model Training
   ├── Train-test split (80/20)
   ├── Feature scaling (RobustScaler)
   ├── Cross-validation setup (5-Fold)
   ├── Define models & hyperparameters
   └── GridSearchCV optimization
   ↓
6. Model Evaluation
   ├── Select best model
   ├── Test set evaluation
   └── Performance metrics
   ↓
7. Model Deployment
   ├── Save model (pickle)
   └── Load & predict
```

---

## 📥 Installation

### Prerequisites:
- Python 3.7 or higher
- pip package manager

### Setup Instructions:

1. **Clone the repository:**
```bash
git clone https://github.com/muhammedshihab1001/housing-price-prediction.git
cd housing-price-prediction
```

2. **Create virtual environment (optional but recommended):**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install required packages:**
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

Or use requirements.txt:
```bash
pip install -r requirements.txt
```

4. **Verify installation:**
```bash
python -c "import sklearn; print(sklearn.__version__)"
```

---

## 🚀 Usage

### Running the Jupyter Notebook:

1. **Start Jupyter Notebook:**
```bash
jupyter notebook
```

2. **Open the notebook file** and run cells sequentially

### Using the Trained Model:

```python
import pickle
import numpy as np

# Load the saved model
with open('best_model.pkl', 'rb') as file:
    model = pickle.load(file)

# Prepare your input data (6 features)
# [floors, total_area, sqft_living, sqft_above, bathrooms, price_per_sqft]
sample_input = [[2.0, 3500, 2000, 1500, 2.5, 150]]

# Make prediction
predicted_price = np.expm1(model.predict(sample_input))
print(f"Predicted House Price: ${predicted_price[0]:,.2f}")
```

### Making Predictions with Scaling:

```python
import pickle
import numpy as np
from sklearn.preprocessing import RobustScaler

# Load model
with open('best_model.pkl', 'rb') as file:
    model = pickle.load(file)

# Your input data
input_data = [[2.0, 3500, 2000, 1500, 2.5, 150]]

# Scale the input (use the same scaler from training)
scaler = RobustScaler()
# Note: In production, save and load the scaler separately
scaled_input = scaler.fit_transform(input_data)

# Predict
predicted_log_price = model.predict(scaled_input)
predicted_price = np.expm1(predicted_log_price)

print(f"Predicted Price: ${predicted_price[0]:,.2f}")
```

---

## 📈 Model Performance

### Best Model: **Random Forest Regressor**

**Hyperparameters:**
- `n_estimators`: 200
- `max_depth`: None

### Performance Metrics:

| Metric | Train (CV) | Test Set |
|--------|-----------|----------|
| **R² Score** | 98.53% | **99.74%** |
| **MAE** | - | 5,246.69 |
| **RMSE** | - | 11,018.73 |

### Model Comparison (Cross-Validation R²):

| Model | CV R² Score |
|-------|-------------|
| Linear Regression (degree=3) | 72.11% |
| Ridge (α=100, degree=3) | 72.84% |
| Lasso (α=0.01, degree=3) | 73.67% |
| **Random Forest** | **98.72%** ⭐ |

### Sample Predictions:

| Sample | Predicted Price | Actual Price | Error |
|--------|----------------|--------------|-------|
| 1 | $946,703.71 | $952,500.00 | -$5,796.29 |
| 2 | $312,789.72 | $312,900.00 | -$110.28 |
| 3 | $448,458.78 | $445,000.00 | $3,458.78 |
| 4 | $495,788.62 | $495,000.00 | $788.62 |
| 5 | $279,654.53 | $275,000.00 | $4,654.53 |

**Average Error on Samples:** ~$2,961.70 (MAE)

---

## 📊 Results & Visualizations

The project includes comprehensive visualizations:

1. **Target Variable Distribution**
   - Histogram with KDE showing price distribution
   - Right-skewed distribution (handled with log transformation)

2. **Correlation Heatmap**
   - Shows relationships between all numerical features
   - Identifies multicollinearity

3. **Feature Relationships**
   - Living Area vs Price scatter plot
   - Bedrooms vs Price scatter plot

4. **Outlier Detection**
   - Boxplots for: price, sqft_living, bedrooms, sqft_basement
   - Identifies extreme values for removal

### Key Insights:
- `sqft_living` has the strongest correlation with price (0.42)
- `bathrooms` and `sqft_above` also show significant correlation
- Log transformation improved model performance significantly
- Random Forest outperformed linear models by ~25% in R² score

---

## 📁 Project Structure

```
housing-price-prediction/
│
├── dataset/
│   └── Housing_Dataset.csv          # Raw dataset
│
├── housing_price_prediction.ipynb   # Main Jupyter notebook
│
├── best_model.pkl                   # Saved trained model
│
├── README.md                        # Project documentation
│
├── requirements.txt                 # Python dependencies
│
└── images/                          # Visualization outputs
    ├── price_distribution.png
    ├── correlation_heatmap.png
    ├── living_area_vs_price.png
    ├── bedrooms_vs_price.png
    └── outlier_detection/
        ├── price_outliers.png
        ├── sqft_living_outliers.png
        ├── bedrooms_outliers.png
        └── basement_outliers.png
```

---

## 🔮 Future Improvements

- [ ] **Advanced Feature Engineering**
  - Create interaction features (e.g., bedrooms × bathrooms)
  - Add age of property (current_year - yr_built)
  - Include neighborhood crime rate, school ratings

- [ ] **Model Enhancements**
  - Try Gradient Boosting (XGBoost, LightGBM, CatBoost)
  - Implement Stacking/Ensemble methods
  - Neural Network regression

- [ ] **Hyperparameter Optimization**
  - Use RandomizedSearchCV for faster tuning
  - Implement Bayesian Optimization (Optuna)

- [ ] **Deployment**
  - Create Flask/FastAPI REST API
  - Build Streamlit web interface
  - Deploy on Heroku/AWS/Azure

- [ ] **Additional Analysis**
  - SHAP values for feature importance
  - Residual analysis
  - Geographic analysis with folium maps

- [ ] **Data Enhancement**
  - Incorporate external data (economic indicators, location data)
  - Time-series analysis for price trends

---

## 🤝 Contributing

Contributions are welcome! Here's how you can help:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 👨‍💻 Author

**Muhammed Shihab P**

`Machine Learning Enthusiast`

---

**⭐ If you found this project helpful, please consider giving it a star!**

---