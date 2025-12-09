import os

BASE_DIR = os.path.abspath(os.path.dirname(__file__))

DATA_CONFIG = {
    "pricing": {
        "path": os.path.join(BASE_DIR, "Data", "raw", "product_pricing_data.xlsx"),
        "task": "regression",
        "target": "价格"
    },
    "credit": {
        "path": os.path.join(BASE_DIR, "Data", "raw", "credit_marketing_data.xlsx"),
        "task": "classification",
        "target": "响应"
    }
}

DEFAULT_DATASET = "pricing"

GBDT_PARAMS = {
    "n_estimators": 500,
    "learning_rate": 0.05,
    "max_depth": 6,
    "min_samples_split": 10,
    "min_samples_leaf": 5,
    "subsample": 0.9,
    "random_state": 42,
}

TEST_SIZE = 0.2
RANDOM_STATE = 42