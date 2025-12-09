# src/feature_engineering.py
import pandas as pd
from sklearn.preprocessing import LabelEncoder

def feature_engineering(df: pd.DataFrame, task: str):
    """
    自动适配中英文列名，超级稳！
    """
    df = df.copy()

    if task == "regression":
        # 自动映射：不管你是中文还是英文，都能认出来
        col_map = {}
        for col in df.columns:
            if col in ['页数', 'pages']:        col_map[col] = 'pages'
            elif col in ['类别', 'category']:   col_map[col] = 'category'
            elif col in ['彩印', 'color_print']: col_map[col] = 'color_print'
            elif col in ['纸张', 'paper_type']: col_map[col] = 'paper_type'
            elif col in ['价格', 'price']:       col_map[col] = 'price'

        df.rename(columns=col_map, inplace=True)

        # 编码类别变量
        le_category = LabelEncoder()
        le_paper = LabelEncoder()

        df['category'] = le_category.fit_transform(df['category'])
        df['paper_type'] = le_paper.fit_transform(df['paper_type'])

        print("Product pricing data processed successfully (supports Chinese/English column names)")
        return df, "price"

    elif task == "classification":
        col_map = {}
        for col in df.columns:
            if col in ['年龄', 'age']:                    col_map[col] = 'age'
            elif col in ['月收入（元）', 'monthly_income']: col_map[col] = 'monthly_income'
            elif col in ['月消费（元）', 'monthly_spend']:  col_map[col] = 'monthly_spend'
            elif col in ['性别', 'gender']:                col_map[col] = 'gender'
            elif col in ['月消费/月收入', 'spend_to_income_ratio']: col_map[col] = 'spend_to_income_ratio'
            elif col in ['响应', 'response']:              col_map[col] = 'response'

        df.rename(columns=col_map, inplace=True)
        print("Credit marketing data processed successfully processed")
        return df, "response"

    else:
        raise ValueError("Unknown task")