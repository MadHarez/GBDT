# src/evaluation.py
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, roc_auc_score, classification_report
)

def evaluate_model(model, X_test, y_test, task: str, dataset_name: str):
    y_pred = model.predict(X_test)

    print("\n" + "="*50)
    print("MODEL EVALUATION RESULTS")
    print("="*50)

    if task == "regression":
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)

        print(f"MAE   : {mae:.2f} 元")
        print(f"RMSE  : {rmse:.2f} 元")
        print(f"R²    : {r2:.4f}")

        # 散点图
        plt.figure(figsize=(8, 6))
        plt.scatter(y_test, y_pred, alpha=0.6, color="#2c7bb6")
        min_val, max_val = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
        plt.xlabel("Actual Price (元)")
        plt.ylabel("Predicted Price (元)")
        plt.title(f"Product Pricing Prediction\nR² = {r2:.4f}")
        plt.tight_layout()
        plt.savefig(f"{dataset_name}_actual_vs_predicted.png", dpi=200)
        plt.show()

    else:  # classification
        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])

        print(f"Accuracy     : {acc:.4f}")
        print(f"ROC-AUC      : {auc:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))

        # ROC曲线
        from sklearn.metrics import roc_curve
        fpr, tpr, _ = roc_curve(y_test, model.predict_proba(X_test)[:, 1])
        plt.figure(figsize=(7, 6))
        plt.plot(fpr, tpr, label=f'AUC = {auc:.4f}', color="#d7191c")
        plt.plot([0, 1], [0, 1], 'k--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve - Credit Card Response Prediction')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig("credit_roc_curve.png", dpi=200)
        plt.show()

    # 特征重要性（通用）
    importances = model.feature_importances_
    feat_df = pd.DataFrame({
        'feature': X_test.columns,
        'importance': importances
    }).sort_values('importance', ascending=False).reset_index(drop=True)

    print("\nTop 10 Feature Importance:")
    print(feat_df.head(10).to_string(index=False))

    # 重要性条形图
    plt.figure(figsize=(8, 5))
    top10 = feat_df.head(10)
    plt.barh(range(len(top10)), top10['importance'], color="#1f77b4")
    plt.yticks(range(len(top10)), top10['feature'])
    plt.gca().invert_yaxis()
    plt.xlabel('Feature Importance')
    plt.title('Top 10 Feature Importance')
    plt.tight_layout()
    plt.savefig(f"{dataset_name}_feature_importance.png", dpi=200)
    plt.show()