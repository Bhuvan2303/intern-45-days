# Day 4 — Train/Validation/Test and Cross-Validation

## Work completed

Compared a Decision Tree and Random Forest in scikit-learn using the Iris dataset. Each model's hyperparameters are tuned with stratified five-fold cross-validation on the training portion. The two tuned candidates are then compared on a separate validation split; the chosen model is refit on train plus validation and evaluated once on the untouched test set.

## Key ideas

- **Training set:** fits model parameters and runs cross-validation for hyperparameter selection.
- **Validation set:** compares candidate model families and supports selection.
- **Test set:** kept untouched until the final evaluation to reduce selection bias.
- **Cross-validation:** divides the training data into folds, repeating fit/validation so results are less dependent on one split.
- **Decision Tree:** learns a series of feature-based decision rules.
- **Random Forest:** aggregates multiple randomized trees, often making predictions less sensitive to one tree's particular structure.

## Caution

The Iris dataset is small. CV and validation scores can vary, and the held-out score describes this selected model on this test split only—not performance on every future dataset. Never choose hyperparameters by repeatedly checking the test set.

## Files

- [`day-04/compare_models.py`](day-04/compare_models.py) — split, CV tuning, validation comparison, final test evaluation, and plot generation.
- [`day-04/README.md`](day-04/README.md) — full workflow and interpretation.
- `day-04/model_comparison.png` — CV and validation comparison.
- `day-04/test_confusion_matrix.png` — final selected-model test results.
