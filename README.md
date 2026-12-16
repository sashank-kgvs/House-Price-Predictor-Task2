# House Price Prediction: Feature Engineering, Model Optimization & Performance Comparison

## Project Overview

This project builds and evaluates a house price prediction system using the **California Housing Dataset**. It extends a basic regression workflow by applying feature scaling, training multiple regression algorithms, comparing their performance, and selecting the best-performing model.

The project was completed as **Artificial Intelligence & Machine Learning – Task 2**.

## Objectives

- Load and inspect the California Housing Dataset.
- Prepare the input features and target variable.
- Apply feature scaling where appropriate.
- Train and evaluate multiple regression models.
- Compare models using RMSE and R² score.
- Visualize prediction performance and model comparison.
- Save and reload the best-performing model using Joblib.

## Dataset

The project uses the California Housing Dataset available through `scikit-learn`.

- **Records:** 20,640
- **Input features:** 8
- **Target variable:** `MedHouseVal`

Input features:

- `MedInc`
- `HouseAge`
- `AveRooms`
- `AveBedrms`
- `Population`
- `AveOccup`
- `Latitude`
- `Longitude`

The dataset contains no missing values in the version used for this project.

## Tools and Technologies

- Python
- Jupyter Notebook
- pandas
- NumPy
- scikit-learn
- Matplotlib
- Joblib

## Methodology

1. Loaded the California Housing Dataset.
2. Inspected the dataset and checked for missing values.
3. Separated the eight input features from the target variable.
4. Split the data into training and testing sets using an 80:20 ratio and `random_state=42`.
5. Applied `StandardScaler` by fitting it on the training data and transforming both training and testing data with the same scaler. The scaled features were used for Linear Regression and Ridge Regression. The Decision Tree model was trained using the original, unscaled features.
6. Trained and evaluated three regression models.
7. Compared model performance using Root Mean Squared Error (RMSE) and R² score.
8. Selected the Decision Tree Regressor based on the results obtained in this experiment.
9. Saved the selected model using Joblib and verified that it could be loaded again.

## Models and Results

The following models were evaluated:

- Linear Regression
- Ridge Regression
- Decision Tree Regressor

| Model | RMSE | R² Score |
|---|---:|---:|
| Decision Tree Regressor | 0.7242 | 0.5997 |
| Ridge Regression | 0.7456 | 0.5758 |
| Linear Regression | 0.7456 | 0.5758 |

**Best-performing model:** Decision Tree Regressor

The Decision Tree Regressor achieved the lowest RMSE and highest R² score among the three models in this experiment.

- **RMSE:** 0.7242
- **R² Score:** 0.5997

A lower RMSE indicates lower prediction error, while a higher R² score indicates that the model explains more of the variation in the target values.

## Visualizations

### Actual vs Predicted Values

The scatter plot compares the actual house values with the values predicted by the selected Decision Tree model.

![Actual vs Predicted](plots/actual_vs_predicted_best_model.png)

### Model Performance Comparison

The comparison chart presents the RMSE and R² scores for the three evaluated models.

![Model Performance Comparison](plots/model_performance_comparison.png)

## Saved Model

The selected model is saved at:

`model/best_house_price_model.joblib`

It can be loaded using:

```python
import joblib

loaded_model = joblib.load("model/best_house_price_model.joblib")
print(type(loaded_model).__name__)
```

The saved file contains the trained Decision Tree Regressor. The notebook's sample prediction and model evaluation workflow are documented in the notebook.

## Project Structure

```text
House-Price-Predictor-Task2/
│
├── AI_ML_Task2_Model_Comparison.ipynb
├── Task2_Model_Comparison_Report.pdf
├── README.md
│
├── model/
│   └── best_house_price_model.joblib
│
└── plots/
    ├── actual_vs_predicted_best_model.png
    └── model_performance_comparison.png
```

## How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/sashank-kgvs/House-Price-Predictor-Task2.git
cd House-Price-Predictor-Task2
```

### 2. Install the required libraries

```bash
pip install numpy pandas scikit-learn matplotlib joblib notebook
```

### 3. Launch Jupyter Notebook

```bash
jupyter notebook
```

### 4. Open and run the notebook

Open `AI_ML_Task2_Model_Comparison.ipynb` and run the cells in order.

The California Housing Dataset is loaded through scikit-learn, so a separate dataset download is not required. An internet connection may be needed the first time the dataset is fetched.

## Conclusion

This project demonstrates a machine learning workflow involving data preparation, feature scaling, training multiple regression models, performance evaluation, and model selection. Based on the measured RMSE and R² scores, the Decision Tree Regressor performed best among the three models tested. The selected model was saved using Joblib for reuse.

---

**Project:** Artificial Intelligence & Machine Learning – Task 2  
**Topic:** Feature Engineering, Model Optimization & Performance Comparison
