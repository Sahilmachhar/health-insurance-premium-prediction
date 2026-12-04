# Health Insurance Premium Prediction Using Machine Learning

## Project Overview

The Health Insurance Premium Prediction System is a machine learning-based web application designed to estimate an individual's health insurance charges based on demographic and lifestyle-related attributes.

The project uses a **Random Forest Regression** algorithm to learn patterns from historical health insurance data and predict insurance charges for new individuals. The trained machine learning model is integrated with a Flask web application, allowing users to enter their personal details and receive an estimated insurance premium.

This project demonstrates an end-to-end machine learning workflow, including data preprocessing, model training, hyperparameter optimization, model evaluation, serialization, and web application deployment.

## Objectives

- Develop a machine learning model to predict health insurance premiums.
- Analyze the relationship between demographic and lifestyle attributes and insurance charges.
- Perform data preprocessing and categorical feature encoding.
- Train a Random Forest Regression model.
- Optimize model performance using GridSearchCV.
- Evaluate the model using standard regression metrics.
- Deploy the trained model using Flask.
- Provide a web interface and REST API for generating predictions.

## Technologies Used

**Programming Language**
- Python

**Machine Learning and Data Processing**
- Scikit-learn
- Pandas
- NumPy

**Web Development**
- Flask
- HTML
- CSS
- JavaScript

**Model Serialization**
- Joblib

**Development Tools**
- Visual Studio Code / PyCharm
- Jupyter Notebook (if used for experimentation)
- Git and GitHub

## Dataset Description

The project uses a health insurance dataset containing demographic and lifestyle information about individuals along with their corresponding insurance charges.

The dataset contains the following features:

| Feature | Description |
|---|---|
| age | Age of the individual |
| sex | Gender of the individual |
| bmi | Body Mass Index |
| children | Number of dependent children |
| smoker | Smoking status |
| region | Geographical region |
| charges | Actual insurance charges (target variable) |

The target variable is `charges`, which represents the insurance cost that the machine learning model aims to predict.

## Machine Learning Approach

The project follows a supervised machine learning regression approach.

### Data Preprocessing

The following preprocessing operations are performed:

- Loading the dataset using Pandas.
- Examining dataset structure and statistical information.
- Checking for missing values.
- Removing records containing missing values.
- Identifying numerical and categorical features.
- Applying Label Encoding to categorical variables.

The trained label encoders are saved using Joblib and reused during prediction to maintain consistency between training and deployment.

### Model Training

A Random Forest Regressor is used as the primary prediction algorithm.

Random Forest is an ensemble learning technique that combines multiple decision trees. Each tree produces an individual prediction, and the final prediction is calculated by averaging the outputs of all trees.

This approach helps capture nonlinear relationships between input features and insurance charges while reducing the variance associated with individual decision trees.

### Train-Test Split

The dataset is divided into two subsets:

- Training dataset: 80%
- Testing dataset: 20%

The training dataset is used to build the model, while the testing dataset is used to evaluate its performance on unseen records.

### Hyperparameter Optimization

GridSearchCV is used to identify an effective combination of Random Forest hyperparameters.

The parameters considered include:

- `n_estimators`
- `max_depth`
- `min_samples_split`
- `min_samples_leaf`
- `max_features`

Five-fold cross-validation is used during hyperparameter optimization to assess model performance across different subsets of the training data.

### Model Evaluation

The model is evaluated using the following regression metrics:

- **R² Score:** Measures how much variation in insurance charges is explained by the model.
- **Mean Absolute Error (MAE):** Measures the average absolute difference between actual and predicted charges.
- **Root Mean Squared Error (RMSE):** Measures prediction error while penalizing larger errors.
- **Cross-Validation Score:** Evaluates the consistency of model performance across different data splits.

Feature importance is also calculated to understand the relative contribution of individual features to the model's predictions.

## Model Architecture

The application consists of two major workflows.

**Model Training Workflow**

Dataset → Data Preprocessing → Categorical Encoding → Train-Test Split → Random Forest Training → Hyperparameter Tuning → Model Evaluation → Model Serialization

**Prediction Workflow**

User Input → Flask Application → Input Processing → Label Encoding → Random Forest Model → Premium Prediction → Display Result

## Project Structure

```text
Health-Insurance-Premium-Prediction/
│
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   └── Health_insurance.csv
│
├── models/
│   ├── insurance_model.pkl
│   ├── label_encoders.pkl
│   └── feature_names.pkl
│
├── templates/
│   └── index.html
│
├── static/
│   ├── css/
│   ├── js/
│   └── images/
│
└── screenshots/
```

## Installation and Setup

Follow these instructions to run the project locally.

### Prerequisites

Make sure Python and Git are installed on your system.

### Step 1: Clone the Repository

```bash
git clone https://github.com/Sahilmachhar/health-insurance-premium-prediction.git
```

### Step 2: Navigate to the Project Directory

```bash
cd health-insurance-premium-prediction
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the virtual environment.

For Windows:

```bash
venv\Scripts\activate
```

For Linux/macOS:

```bash
source venv/bin/activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Train the Machine Learning Model (Optional)

If the trained model files are not included in the repository, execute:

```bash
python train_model.py
```

This script trains and optimizes the Random Forest model and generates the following files:

- insurance_model.pkl
- label_encoders.pkl
- feature_names.pkl

### Step 6: Run the Flask Application

```bash
python app.py
```

### Step 7: Open the Application

Open your web browser and visit:

```text
http://127.0.0.1:5000/
```

Enter the required details and submit the form to obtain the predicted health insurance premium.

## REST API

The application also provides a REST API endpoint for programmatic predictions.

**Endpoint:**

```text
POST /api/predict
```

**Example Request:**

```json
{
    "age": 35,
    "sex": "male",
    "bmi": 27.5,
    "children": 2,
    "smoker": "yes",
    "region": "southwest"
}
```

**Example Successful Response:**

```json
{
    "prediction": 16845.30,
    "status": "success"
}
```

The numerical prediction above is illustrative. Actual output depends on the trained model and supplied input.

## Key Features

- Machine learning-based insurance charge prediction.
- Random Forest Regression algorithm.
- Automated categorical feature encoding.
- Hyperparameter optimization using GridSearchCV.
- Five-fold cross-validation.
- Model evaluation using multiple regression metrics.
- Feature importance analysis.
- Interactive Flask web application.
- JSON-based REST API.
- Saved model artifacts for reuse without retraining.

## Limitations

- Prediction quality depends on the size and quality of the training dataset.
- The model uses a limited set of demographic and lifestyle features.
- Detailed medical history and pre-existing health conditions are not included.
- The predicted amount is an estimate based on historical data and is not an official insurance quotation.
- The system is developed as an academic and learning project and is not intended to replace professional insurance underwriting.

## Future Enhancements

- Incorporate additional medical and lifestyle features.
- Experiment with algorithms such as XGBoost, LightGBM and Gradient Boosting.
- Implement SHAP for explainable predictions.
- Improve the user interface and add interactive visualizations.
- Integrate a database to store prediction history.
- Deploy the application on a cloud platform.
- Develop a mobile-friendly interface.
- Implement authentication and secure user data handling.

## Learning Outcomes

Through this project, practical knowledge was gained in:

- Data preprocessing and exploratory data analysis.
- Supervised machine learning and regression.
- Decision trees and ensemble learning.
- Random Forest model development.
- Hyperparameter tuning and cross-validation.
- Regression model evaluation.
- Saving and loading machine learning models.
- Flask backend development.
- REST API implementation.
- Integration of machine learning models with web applications.

## Author

**Sahil Machhar**

Machine Learning | Python | Flask | Data Science

GitHub: https://github.com/Sahilmachhar

## Disclaimer

This project is developed for educational and self-learning purposes. The predictions generated by the application are estimates based on the training dataset and should not be considered actual insurance quotations or professional financial advice.
