# Dataset and saved split

Source: the scikit-learn `load_digits()` dataset (Optical Recognition of Handwritten Digits; see https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html). The bundled dataset is accessed through scikit-learn, not scraped or manually collected. There are 1,797 samples, 8 × 8 grayscale images, integer intensities 0–16 and labels 0–9. Flattening is row-major.

- `digits_split.npz`: arrays `X_train`, `y_train`, `X_test`, `y_test`, `train_indices`, `test_indices`; default seed 42, stratified 80/20 split.
- `train_samples.csv`, `test_samples.csv`: readable exports with source index, label and 64 pixels.
- Recreate with `python train_model.py` followed by `python export_data.py` from the project root. The artifact metadata records the exact hash and split configuration. `verify_artifacts.py` checks that the split and model match and that train/test indices do not overlap.

Do not include the held-out set when fitting the classifier. For hyperparameter selection, create a validation split within training data. The browser demo uses the held-out CSV for illustration, not training. Freehand drawings are outside the official dataset distribution and may be misclassified.
