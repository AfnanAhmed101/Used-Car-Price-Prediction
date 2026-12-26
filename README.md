# Used Car Price Prediction

An end-to-end machine learning regression project that predicts used car prices based on vehicle specifications, brand, mileage, and other features.

## Project Overview

This project explores and develops machine learning models to estimate the selling prices of used vehicles. It covers the complete machine learning workflow, from exploratory data analysis and preprocessing to model experimentation and hyperparameter tuning.

## Dataset

- **Source:** [Kaggle – Used Car Price Prediction Dataset](https://www.kaggle.com/datasets/taeefnajib/used-car-price-prediction-dataset)
- **Records:** 4,009
- **Target variable:** `price`
- **Features:** Vehicle brand, model, model year, mileage, fuel type, engine specifications, transmission, exterior and interior colors, accident history, and clean title status.

## Workflow

### 1. Exploratory Data Analysis

- Analyzed numerical and categorical features.
- Examined distributions, relationships, and outliers.
- Investigated factors affecting used car prices.

### 2. Data Preprocessing

- Converted price and mileage into numerical values.
- Handled missing values.
- Extracted horsepower, engine displacement, cylinder count, and engine type.
- Created a car age feature.

### 3. Model Experimentation

Seven regression models were evaluated:

- Linear Regression
- Ridge Regression
- Lasso Regression
- Decision Tree
- Random Forest
- SGD Regressor
- XGBoost Regressor

### 4. Hyperparameter Tuning

Used `RandomizedSearchCV` to optimize the XGBoost model and identify the best hyperparameter configuration.

## Model Evaluation

The following results were obtained on the test set, alongside 5-fold cross-validation results.

| Model             |        MSE |        RMSE |        MAE |    CV RMSE |
| ----------------- | ---------: | ----------: | ---------: | ---------: |
| Linear Regression |     19.30B |     138,919 |     22,297 |     27,820 |
| Ridge Regression  |     18.54B |     136,170 |     20,071 |     26,983 |
| Lasso Regression  |     19.13B |     138,312 |     20,026 |     26,773 |
| Decision Tree     |     18.73B |     136,868 |     21,152 |     34,206 |
| Random Forest     |     17.71B |     133,072 |     18,314 |     26,655 |
| SGD Regressor     |     18.48B |     135,927 |     20,904 |     28,123 |
| XGBoost Regressor |     18.07B |     134,432 |     17,529 |     26,295 |
| **Tuned XGBoost** | **17.77B** | **133,307** | **17,249** | **22,611** |

*Note: MSE values are rounded to billions. All other metrics are in USD.*

## Final Model

**Tuned XGBoost Regressor**

The tuned XGBoost model achieved the lowest cross-validation RMSE among the evaluated models. The trained and tuned XGBoost model is saved in the `models/tuned/` directory and can be reused for predictions without retraining.

The test RMSE is considerably higher than the cross-validation RMSE due to extreme luxury-car prices and outliers in the test set.

## Tech Stack

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- XGBoost
- Jupyter Notebook
- Git & GitHub
- Docker
- Pytest
- Streamlit

## Project Structure

```text
Used-Car-Price-Prediction/
│
├── data/
│   ├── raw/  
│   └── processed/ 
│
├── notebooks/
│   ├── 01_eda.ipynb 
│   ├── 02_preprocessing.ipynb 
│   └── 03_model_experiments.ipynb
│
├── src/
│   ├── preprocessing/ 
│   │   └── preprocess.py   
│   │
│   ├── features/
│   │   └── build_features.py  
│   │
│   ├── models/
│   │   ├── train.py  
│   │   ├── evaluate.py
│   │   └── predict.py
│   │
│   └── utils/
│
├── tests/
│   ├── test_preprocessing.py
│   ├── test_features.py
│   ├── test_model.py
│   └── test_predictions.py
│
├── models/
│   ├── trained/ 
│   └── tuned/ 
│
├── app/
│   └── app.py
│
├── .gitignore
├── .dockerignore 
├── main.py
├── Dockerfile
├── requirements.txt 
└── README.md

```

## Future Improvements

- Complete the prediction and evaluation modules.
- Develop a Streamlit application for interactive predictions.
- Add automated tests.
- Containerize the application using Docker.

