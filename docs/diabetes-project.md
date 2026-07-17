
# Diabetes Risk Classification


## Project Overview

## Project Overview



This project applies supervised machine learning techniques to classify survey participants as either:



- **No Diabetes**

- **Diabetes**



The model uses health, lifestyle, and demographic indicators from the diabetes dataset.



> This project is an educational machine learning example and is not a medical diagnosis tool.



## Research Question



Can a Decision Tree Classifier use health and lifestyle indicators to identify participants associated with diabetes?



## Dataset



The original dataset contains:



| Item | Value |

|---|---:|

| Original records | 70,692 |

| Predictor features | 21 |

| Missing values | 0 |

| Duplicate records | 1,635 |

| Clean records | 69,057 |



The target variable is `Diabetes_binary`:



- `0` = No Diabetes

- `1` = Diabetes



The original target classes were evenly balanced at 50% each.



## Features



The model uses 21 predictor features, including:



- High blood pressure

- High cholesterol

- Body mass index

- Smoking status

- Physical activity

- General health

- Physical health

- Age

- Education

- Income



## Project Workflow



The project performs the following steps:



1. Loads and validates the dataset.

2. Checks required columns and target values.

3. Removes missing and duplicate records.

4. Uses stratified training, validation, and testing splits.

5. Compares Decision Tree depths from 2 through 12.

6. Selects the best depth using validation F1-score and recall.

7. Trains the final model using the selected depth.

8. Evaluates the model on unseen test data.

9. Saves predictions, feature importance, and visualizations.



## Model Selection



The validation process selected:



| Setting | Selected value |

|---|---:|

| Model | Decision Tree Classifier |

| Maximum tree depth | 8 |

| Minimum samples per leaf | 50 |

| Random state | 42 |



## Final Test Results



The final model was evaluated on 13,812 unseen test records.



| Metric | Result |

|---|---:|

| Accuracy | 73.3% |

| Precision for Diabetes | 71.4% |

| Recall for Diabetes | 79.1% |

| F1-score for Diabetes | 75.1% |



The recall result indicates that the model detected approximately 79% of the diabetes cases in the test data.



## Confusion Matrix



![Diabetes confusion matrix](images/diabetes_confusion_matrix_sabri.png)



The confusion matrix shows the model's correct and incorrect classifications for both target classes.



## Model Depth Comparison



![Decision Tree depth comparison](images/diabetes_depth_comparison_sabri.png)



Tree depths from 2 through 12 were compared before selecting the final depth of 8.



## Feature Importance



![Diabetes feature importance](images/diabetes_feature_importance_sabri.png)



The five most influential model features were:



| Rank | Feature | Importance |

|---:|---|---:|

| 1 | HighBP | 0.4307 |

| 2 | GenHlth | 0.2781 |

| 3 | BMI | 0.1081 |

| 4 | Age | 0.0987 |

| 5 | HighChol | 0.0456 |



Feature importance describes how the model used each variable. It does not establish medical causation.



## Decision Tree



![Diabetes Decision Tree](images/diabetes_decision_tree_sabri.png)



The visualization displays the first three levels of the trained Decision Tree.



## Generated Files



The project creates:



- `outputs/diabetes_predictions_sabri.csv`

- `outputs/diabetes_feature_importance_sabri.csv`

- `docs/images/diabetes_class_distribution_sabri.png`

- `docs/images/diabetes_confusion_matrix_sabri.png`

- `docs/images/diabetes_depth_comparison_sabri.png`

- `docs/images/diabetes_feature_importance_sabri.png`

- `docs/images/diabetes_decision_tree_sabri.png`



## Run the Project



From the project root folder, run:



```shell

uv run python -m mlstudio.app_diabetes_sabri

Notebook



The fully executed analysis is available in:



https://github.com/sabrouch36/ml-03-classification/blob/main/notebooks/ml_03_diabetes_sabri.ipynb


Key Finding



The Decision Tree achieved a diabetes recall of 79.1%. High blood pressure, general health, BMI, age, and high cholesterol were the most influential features in the model's decisions.



The results demonstrate how classification metrics and model interpretability can be used to evaluate a real-world binary classification problem.
