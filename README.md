
# House Price Prediction Using Support Vector Regression

This project builds a complete machine learning pipeline for predicting house prices using the King County house sales dataset. The model uses Support Vector Regression with an RBF kernel, PCA dimensionality reduction, feature engineering, outlier capping, and target transformation to improve prediction performance.

The project also includes an interactive Streamlit web application where users can upload the dataset, train the model, evaluate performance, and predict the price of a single house by entering property features such as bedrooms, bathrooms, living area, lot size, grade, location, year built, and renovation details.

## Key Features
- Exploratory Data Analysis with visualizations
- Feature engineering from sale date, house age, and renovation status
- Outlier handling using IQR clipping
- StandardScaler and OneHotEncoder preprocessing
- PCA dimensionality reduction
- Support Vector Regression model
- GridSearchCV hyperparameter tuning
- Model evaluation using MAE, RMSE, and R² score
- Streamlit interface for training, evaluation, and prediction

## Final Result
The tuned SVR model achieved an R² score of 0.7968 on the test set, meaning it explains approximately 79.68% of the variation in house prices.
