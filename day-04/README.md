# Day 4 — Decision Tree vs Random Forest

This experiment compares a tuned Decision Tree and Random Forest classifier using scikit-learn and the real Iris dataset bundled with scikit-learn. It demonstrates stratified train/validation/test splits and five-fold cross-validation while keeping the test set out of model selection.

## Run

From the repository root:

```bash
python3 -m pip install -r day-04/requirements.txt
python3 day-04/compare_models.py
```

The script saves `model_comparison.csv`, `model_comparison.png`, and `test_confusion_matrix.png` in this folder. The comparison table contains each model's best cross-validation mean and validation accuracy, plus its selected hyperparameters.

## Evaluation design

The 150 Iris examples are stratified into 60% training, 20% validation, and 20% test. Each model's hyperparameters are selected using five-fold stratified cross-validation on the training split only. The tuned models are compared on the validation split; the model with the better validation accuracy is selected, with cross-validation mean used to break an exact tie. The selected model is then refit on training plus validation data and evaluated once on the untouched test set.

The test score is not used to select a model or tune parameters. This separation reduces optimistic bias from repeatedly checking the test data. `random_state=42` makes the splits and model runs reproducible.

## What to look for

A Decision Tree learns a sequence of feature-based rules. A Random Forest averages predictions from many trees trained with randomness in their data/features, which can reduce instability relative to a single tree. Cross-validation gives a more stable training estimate than one split; validation supports model selection; the final test set gives a held-out estimate for the selected model.

The Iris dataset is small and familiar, so results are an instructional comparison—not evidence that either model is generally superior. Scores can change with the split, search grid, and dataset. Do not compare or select models using the held-out test result.

Dataset documentation: [scikit-learn `load_iris`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html).
