# Model artifacts

`digit_model.joblib` is the trained StandardScaler + RBF SVC pipeline. `digit_model.json` is its training record, including model and data hashes and held-out evaluation. The reference model was generated here by executing `train_model.py` with default arguments. Use the pinned dependencies or regenerate the artifact in your environment. Never load an untrusted pickle/joblib artifact. Stop all services before retraining and restart them together after retraining.
