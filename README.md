# AI 醫療新時代：以機器學習輔助乳癌良惡性預測

期末專題（Python）。使用 scikit-learn 內建的 Breast Cancer Wisconsin (Diagnostic) 資料集，
比較邏輯迴歸、支援向量機（SVM）、隨機森林三種模型，並加入超參數調整與 ROC / AUC 分析。

## 研究問題
1. 哪一種模型預測乳房腫瘤良惡性的表現最好？
2. 模型判斷時最重視哪些特徵？
3. AI 用在醫療有哪些限制與風險？

## 環境與執行
```bash
pip install scikit-learn pandas matplotlib
python ai_medical_demo.py
```
隨機種子固定為 42，結果可重現。

## 程式流程
1. 載入資料（569 筆、30 個特徵；0 = 惡性、1 = 良性）
2. 切分訓練集 80% / 測試集 20%（分層抽樣）
3. 建立三種模型（標準化與模型以 pipeline 串接，避免資料洩漏）
4. 以測試集評估：準確率、精確率、召回率（惡性為陽性類別）、AUC，另做 5 折交叉驗證
5. 隨機森林特徵重要性 Top 5
6. GridSearchCV 超參數調整（只用訓練集做 5 折交叉驗證，測試集不參與）
7. 繪製 ROC 曲線

## 輸出
- `results.json`：所有指標、調參結果、ROC 座標
- `feature_importance.png`：特徵重要性圖
- `roc_curve.png`：ROC 曲線圖

## 組員分工
請填寫：姓名／負責項目／完成 %
