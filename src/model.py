# src/model.py
from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from config import GBDT_PARAMS, TEST_SIZE, RANDOM_STATE
import joblib
import os


def train_model(X, y, task: str):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    if task == "regression":
        model = GradientBoostingRegressor(**GBDT_PARAMS)
        model_name = "gbdt_pricing_model.pkl"
    else:
        model = GradientBoostingClassifier(**GBDT_PARAMS)
        model_name = "gbdt_credit_classifier.pkl"

    model.fit(X_train, y_train)

    print(f"Training completed → Test {'R²' if task=='regression' else 'Accuracy'}: {model.score(X_test, y_test):.4f}")

    # 保存模型
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, os.path.join("models", model_name))
    print(f"Model saved → models/{model_name}")

    return model, X_test, y_test