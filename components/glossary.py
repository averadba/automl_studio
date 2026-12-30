"""Plain-language explanations of statistical concepts shown in expanders and tooltips."""

GLOSSARY = {
    "cv": ("Cross-validation", "The training data is split into k folds; each model is trained k times, each time "
           "validated on the fold it did not see. The mean shows expected performance, the standard deviation how "
           "stable it is across data subsets."),
    "holdout": ("Final holdout test set", "A partition set aside before any modeling. It is only used once, after "
                "ranking, to estimate performance on unseen data. Using it for selection or tuning would make that "
                "estimate optimistic."),
    "oof": ("Out-of-fold predictions", "Predictions for each training row from the model that did not see that row "
            "during cross-validation. They are a fair basis for leaderboards, threshold choice and calibration."),
    "leakage": ("Data leakage", "Information in the features that would not be available at prediction time — for "
                "example a value recorded after the outcome. It produces excellent validation scores that collapse in "
                "production."),
    "stratified": ("Stratified split", "Keeps the class proportions identical across partitions — important for "
                   "imbalanced targets."),
    "group": ("Group split", "All rows of the same entity (customer, patient, store) go to the same partition, "
              "so the model is evaluated on entities it has never seen."),
    "time": ("Time-based split", "Trains on the past and tests on the future (out-of-time validation), mirroring "
             "how the model will be used."),
    "roc_auc": ("ROC AUC", "Probability that a randomly chosen positive case is scored above a randomly chosen "
                "negative one. 0.5 = random, 1.0 = perfect ranking. Insensitive to the decision threshold."),
    "average_precision": ("Average precision (PR AUC)", "Summarises the precision-recall curve; more informative than "
                          "ROC AUC when positives are rare. Its baseline equals the positive rate."),
    "balanced_accuracy": ("Balanced accuracy", "Average recall over classes; not inflated by a dominant class."),
    "f1": ("F1 score", "Harmonic mean of precision and recall at the chosen threshold."),
    "mcc": ("Matthews correlation coefficient", "Correlation between predicted and actual classes using all four "
            "confusion-matrix cells; robust to imbalance. Ranges -1 to 1."),
    "log_loss": ("Log loss", "Penalises confident wrong probabilities; lower is better. Sensitive to calibration."),
    "brier": ("Brier score", "Mean squared error of predicted probabilities; lower is better."),
    "rmse": ("RMSE", "Square root of the mean squared error, in target units; penalises large errors."),
    "mae": ("MAE", "Average absolute error in target units; robust to outliers."),
    "r2": ("R²", "Share of target variance explained relative to predicting the mean. Can be negative."),
    "mape": ("MAPE", "Mean absolute percentage error. Undefined when actual values are zero, so it is omitted then."),
    "smape": ("SMAPE", "Symmetric percentage error bounded between 0% and 200%; defined when actuals are zero."),
    "threshold": ("Decision threshold", "Binary predictions are made by comparing the positive-class probability "
                  "to a threshold (default 0.50). Choose it on validation data in Threshold optimization; never on the final test set."),
    "calibration": ("Calibration", "Whether predicted probabilities match observed frequencies: among cases scored "
                    "0.3, about 30% should be positive."),
    "overfitting": ("Train/validation gap", "A large gap between training and validation scores can indicate "
                    "overfitting, but its size depends on the model and the data; treat it as a prompt to investigate."),
    "skewness": ("Skewness", "Asymmetry of a distribution. Values beyond about ±1 indicate a long tail; log or "
                 "power transforms may help linear models."),
    "kurtosis": ("Kurtosis (excess)", "Tail heaviness relative to a normal distribution (0). High values mean more "
                 "extreme values."),
    "iqr": ("Interquartile range", "Distance between the 25th and 75th percentiles. Values beyond 1.5×IQR from the "
            "quartiles are conventionally flagged as potential outliers."),
    "psi": ("Population stability index", "Measures distribution shift between a reference and a current sample: "
            "< 0.1 little change, 0.1-0.25 moderate, > 0.25 significant (conventional rules of thumb)."),
}
