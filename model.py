"""模型定義：只提供 build_model()，回傳尚未訓練的 Pipeline。

本檔不可讀取任何檔案；補值必須放在 Pipeline 裡，才會只用訓練折計算。
"""

from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_model():
    """中位數補值、標準化，再平均邏輯斯迴歸與隨機森林的預測機率。"""
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", VotingClassifier([
            ("logistic", LogisticRegression(C=0.01, max_iter=1000)),
            ("forest", RandomForestClassifier(
                n_estimators=300, min_samples_leaf=30, random_state=42)),
        ], voting="soft")),
    ])
