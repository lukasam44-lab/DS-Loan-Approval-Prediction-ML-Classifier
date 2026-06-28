Loan Approval Prediction — Machine Learning Classifier 🏦

A machine learning project that predicts whether a loan application will be approved or denied, using logistic regression. The project covers the full classification workflow: data preparation, model training, reliable evaluation, and interpretation of which factors most influence loan decisions.

📌 Overview

Using applicant data such as age, income, credit score, occupation, education level, and marital status, this project builds and evaluates a model that classifies loan applications as approved or denied. Beyond just training a model, it focuses on evaluating performance reliably and understanding what drives the predictions.

🛠️ Tools & Libraries

- Python
- Pandas & NumPy — data preparation and manipulation
- scikit-learn — model building, evaluation, and cross-validation
- Matplotlib & Seaborn — visualization
- Jupyter Notebook — analysis environment


🔍 Workflow

Data preparation — checked for missing values and reviewed the data
Encoding — converted categorical features into numeric form using one-hot encoding (pd.get_dummies with drop_first=True to avoid redundancy)
Feature/target split — separated the input features (X) from the target (loan status)
Train/test split — divided the data using train_test_split (80% train / 20% test) to enable honest evaluation on unseen data
Model training — trained a LogisticRegression classifier
Prediction — generated predictions on the held-out test set
Evaluation — measured performance with accuracy, and validated reliability using 5-fold cross-validation (cross_val_score) to confirm the model performs consistently across different data splits
Interpretation — built a feature importance chart from the model's coefficients to identify which factors most influence approval vs. denial


📈 Key Outputs

- Accuracy score on the test set
- Cross-validation scores across 5 folds, giving a reliable performance estimate and showing model stability
- Feature importance visualization — a ranked bar chart showing which applicant features push toward approval or denial

📝 Key Takeaways

This project demonstrates a complete supervised classification workflow — from encoding categorical data and splitting it properly, through training a logistic regression model, to evaluating it reliably with cross-validation rather than a single split. The feature importance analysis adds interpretability, turning the model's learned coefficients into a clear picture of what drives loan decisions.

🔭 Possible Improvements

- Apply feature scaling (standardization) so coefficient magnitudes are directly comparable and the model converges more efficiently
- Use a Pipeline to combine scaling with the model so preprocessing happens correctly within each cross-validation fold
- Examine the confusion matrix and precision/recall to understand performance on each class, especially if the data is imbalanced
- Try additional models (e.g. random forest) for comparison
