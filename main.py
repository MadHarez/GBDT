# main.py
import argparse
from src.data_loader import load_dataset
from src.feature_engineering import feature_engineering
from src.model import train_model
from src.evaluation import evaluate_model
from src.utils import ensure_directories


def main():
    parser = argparse.ArgumentParser(description="GBDT Pricing & Credit Marketing Models")
    parser.add_argument(
        "--dataset",
        type=str,
        default="pricing",
        choices=["pricing", "credit"],
        help="Choose dataset: 'pricing' or 'credit' (default: pricing)"
    )
    args = parser.parse_args()

    ensure_directories()

    print("=" * 60)
    print(f"  STARTING GBDT MODEL TRAINING - {args.dataset.upper()} DATASET")
    print("=" * 60)

    # 1. 加载数据
    df, task, _ = load_dataset(args.dataset)   # 忽略 config 里的 target

    # 2. 特征工程（返回正确的英文 target 列名）
    df_processed, target_col = feature_engineering(df, task)

    # 3. 分离 X y
    X = df_processed.drop(columns=target_col)
    y = df_processed[target_col]

    print(f"\nFeature shape: {X.shape} | Target: {target_col} ({task})")

    # 4. 训练模型
    model, X_test, y_test = train_model(X, y, task)

    # 5. 评估 + 可视化
    evaluate_model(model, X_test, y_test, task, args.dataset)

    print("\nAll done! Model and plots saved.")
    print(f"→ Model:   models/gbdt_{args.dataset}_model.pkl")
    print(f"→ Plot:    {args.dataset}_actual_vs_predicted.png")


if __name__ == "__main__":
    main()