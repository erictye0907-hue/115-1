"""
Python 期末專題：AI醫療新時代 —— 以 Python 實作乳癌良惡性預測
資料集：scikit-learn 內建 Breast Cancer Wisconsin (Diagnostic)
執行：pip install scikit-learn pandas matplotlib
      python ai_medical_python.py
輸出：results.json、feature_importance.png、roc_curve.png
"""
import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, recall_score, precision_score,
                             confusion_matrix, roc_auc_score, roc_curve)

SEED = 42

# 1. 載入資料（0 = 惡性 malignant, 1 = 良性 benign）
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target
print("樣本數:", X.shape[0], "特徵數:", X.shape[1])
print("惡性:", int((y == 0).sum()), "良性:", int((y == 1).sum()))

# 2. 切分訓練 / 測試集（80% / 20%，分層抽樣）
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y)

# 3. 建立三種模型（預設參數）
models = {
    "邏輯迴歸": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "支援向量機": make_pipeline(StandardScaler(), SVC(kernel="rbf")),
    "隨機森林": RandomForestClassifier(n_estimators=200, random_state=SEED),
}

def malignant_score(model, data):
    """模型對「惡性」的分數：有機率就用機率；SVM 則用決策函數（取負號，分數越高越像惡性）"""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(data)[:, 0]
    return -model.decision_function(data)

def evaluate(model):
    """在測試集上評估；以「惡性」(0) 為陽性類別，召回率 = 抓出癌症的能力"""
    pred = model.predict(X_test)
    return {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, pos_label=0),
        "recall": recall_score(y_test, pred, pos_label=0),
        "auc": roc_auc_score(y_test == 0, malignant_score(model, X_test)),
        "cm": confusion_matrix(y_test, pred, labels=[0, 1]).tolist(),
    }

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    results[name] = evaluate(model)
    results[name]["cv5"] = cross_val_score(model, X, y, cv=5).mean()
    print(name, {k: (round(v, 4) if not isinstance(v, list) else v) for k, v in results[name].items()})

# 4. 特徵重要性（隨機森林）
rf = models["隨機森林"]
imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
top5 = imp.head(5)
print(top5)

plt.figure(figsize=(6, 4))
top5[::-1].plot(kind="barh", color="#0F766E")
plt.title("Top 5 Feature Importance (Random Forest)")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
plt.close()

# 5. 進階：超參數調整（GridSearchCV，只用訓練集做 5 折交叉驗證，測試集完全不參與）
param_grids = {
    "邏輯迴歸": {"logisticregression__C": [0.01, 0.1, 1, 10, 100]},
    "支援向量機": {"svc__C": [0.1, 1, 10, 100], "svc__gamma": ["scale", 0.001, 0.01, 0.1]},
    "隨機森林": {"max_depth": [None, 5, 10], "min_samples_leaf": [1, 2, 4]},
}
tuned = {}
for name, model in models.items():
    gs = GridSearchCV(model, param_grids[name], cv=5, scoring="roc_auc")
    gs.fit(X_train, y_train)
    tuned[name] = evaluate(gs.best_estimator_)
    tuned[name]["best_params"] = {k.split("__")[-1]: v for k, v in gs.best_params_.items()}
    tuned[name]["train_cv_auc"] = gs.best_score_
    tuned[name]["_model"] = gs.best_estimator_
    print("調參後", name, tuned[name]["best_params"],
          {k: round(v, 4) for k, v in tuned[name].items() if isinstance(v, float)})

# 6. 進階：ROC 曲線（測試集，調參後模型）
plt.figure(figsize=(5, 4.5))
roc_points = {}
for name, r in tuned.items():
    fpr, tpr, _ = roc_curve(y_test == 0, malignant_score(r["_model"], X_test))
    roc_points[name] = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
    plt.plot(fpr, tpr, label=f"{name} (AUC={r['auc']:.3f})")
plt.plot([0, 1], [0, 1], "k--", lw=1)
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate (Recall)")
plt.title("ROC Curve (malignant = positive)")
plt.legend(loc="lower right"); plt.tight_layout()
plt.savefig("roc_curve.png", dpi=150)
plt.close()
for r in tuned.values():
    r.pop("_model")

# 指定 utf-8，避免在不同語系的 Windows 上寫入中文時出現編碼錯誤
with open("results.json", "w", encoding="utf-8") as f:
    json.dump({"results": results, "tuned": tuned, "roc": roc_points, "top5": top5.to_dict(),
               "n": int(X.shape[0]), "features": int(X.shape[1]),
               "malignant": int((y == 0).sum()), "benign": int((y == 1).sum()),
               "test_n": int(len(y_test))},
              f, ensure_ascii=False, indent=2)
