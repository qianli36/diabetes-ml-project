# Diabetes Risk Prediction usingMachine Learning

A comprehensive machine learning project that predict diabetes risk based on medical diagnostic measurements. This project demonstrates the complete data science pipeline from data cleaning to model deployment.

## Quick Summary
- **BestModel**: Random Forest (77.9% Accuracy)
- **Most Stable**: KNN (75.3% Accuracy, 7.8% overfitting)
- **Top Predictor**: Glucose (correlation: 0.493)
- **Highest Risk Group**: Combined high glucose + high BMI (75.7% duavetes rate)

## Key Results
|       Metric       |           Value          |
| ------------------ | ------------------------ |
|   Total Patients   |            768           |
|   Diabetes Rate    |           34.9%          |
|   Best Accuracy    |   77.9% (Random Forest)  |    
|   Top 3 Features   |     Glucose, BMI, Age    |
| High-Risk Criteria | Clucose > 140 & BMI > 30 |
|   High_Risk Rate   |           75,7%          |

## Quick Start

```bash
# Install dependencies
pip install pandas numpy scikit-learn matplotlib seaborn jupyter

# Launch Jupyter
jupyter notebook

# Open notebook / Diabetes_analysis.ipynb
# Run all: Kdrnel -> Restart & Run All
```

##  Project Structure

```
diabetes-ml-project/
├── data/
│   ├── raw/diabetes.csv
│   └── processed/diabetes_cleaned.csv
├── notebook/Diabetes_analysis.ipynb    # Main analysis
├── models/best_model.pkl
├── reports/
│   ├── model_results.csv
│   └── feature_importance.csv
└── Data processing/
    ├── load_data.py
    ├── clean_data.py
    └── train_models.py
```

## Methodology
### Data Cleaning (652 invalid values fixed)

``` Python
# Replace 0 -> NaN -> Median
df[col] = df[col].replace(0, np.nan).fillna(df[col].median())
```


### Train-Test Split (80/20, stratified)
```Python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
```


### Featre Scaling
```Python
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

### Model Training (5 algorithms)
- Logistic Regression
- Decision Tree
- Random Forest (BEST)
- SVM


## Model Performance
 
|     Model     |  Train  |  Test  |  Gap  |    Status   |
| ------------- | ------- | ------ | ----- | ----------- |
| Random Forest |  100.0% |  77.9% | 22.1% | Overfitting |
|      KNN      |  83.1%  |  75.3% | 7.8%  |    Best     |
|      SVM      |  84.0%  |  74.0% | 10.0% |    Good     |
| Logistic Reg  |  79.6%  |  70.8% | 8.8%  |    Good     |
| Decision Tree |  100.0% |  68.2% | 31.8% |    Severe   |


## Feature Importance

|   Rank  |        Feature           | Importance | Correlation |
| ------- | ------------------------ |------------| ----------- |
|    1    |      Glucose             |   0.493    |    +0.493   |
|    2    |      BMI                 |   0.312    |    +0.312   |
|    3    |      Age                 |   0.238    |    +0.238   |
|    4    |      Pregnancies         |   0.222    |    +0.222   |
|    5    |      SkinThickness       |   0.215    |    +0.215   |
|    6    |      Insulin             |   0.204    |    +0.204   |
|    7    | DiabetesPedigreeFunction |   0.174    |    +0.174   |
|    8    |      BloodPressure       |   0.166    |    +0.166   | 


### Scientific Insights

1. **Glucose is the strongest predictor** (0.493 correlation)
   - Diabetic patients: 142.1 mg/dL average
   - Non-diabetic: 110.7 mg/dL
   - Difference: +31.4 mg/dL

2. **Combined risks multiply danger**
   - High glucose: 68.8% diabetes rate
   - High BMI: 45.6% diabetes rate
   - **Both**: 75.7% diabetes rate

3. **Age relationship is non-linear**
   - Peak risk: 45-60 years (56.0%)
   - Senior (>60): Lower risk (25.9%)
   - Possible survival bias

4. **Blood pressure is weakest predictor**
   - Correlation: only 0.166
   - Challenges common medical assumptions

5. **Simple models can outperform complex ones**
   - KNN more stable than Random Forest
   - Lower overfitting = better real-world performance



## Technologies

```
pandas, numpy, scikit-learn, matplotlib, seaborn, jupyter
```# -diabetes-ml-project
