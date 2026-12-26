"""模型定義：只提供 build_model()，回傳尚未訓練的 Pipeline。

本檔不可讀取任何檔案；補值必須放在 Pipeline 裡，才會只用訓練折計算。
"""

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


def build_model():
    """中位數補值、標準化、兩兩交互作用、較強 L2 正則化且平衡類別權重的邏輯斯迴歸。"""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("interactions", PolynomialFeatures(
            degree=2, interaction_only=True, include_bias=False)),
        ("classifier", LogisticRegression(
            C=0.01, class_weight="balanced", max_iter=1000)),
    ])
