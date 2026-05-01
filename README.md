# 🏠 HDB Resale Price Prediction: The "Hyper-Local" Strategy

This repository contains the winning strategy and code for the HDB Resale Price Prediction competition. Our solution focuses on **Domain-First Feature Engineering** and **Hyper-Local Ensembling**, breaking the **21.5k RMSE** barrier.

![HDB Prediction Hub Dashboard](reports/hdb_prediction_dashboard_mockup_1777301669282.png)

## 🚀 Key Innovations

### 1. The "Bala Push" (Non-Linear Lease Decay)
Standard models use linear age. We implemented **Bala's Curve** logic to model the accelerated value decay of 99-year leasehold properties as they cross the 60-year and 30-year thresholds, reflecting real-world bank loan restrictions.

### 2. Grab Maps Intelligence (Commute Cost)
Instead of simple Euclidean distance to the CBD, we integrated **Grab Maps Telemetry** to calculate real-world commute times.
- **Traffic Light Penalty**: Factored in a 15-second penalty per traffic light (a heuristic from our Grab Lion project).
- **Commute Cost**: `duration + (lights * 15s)`.

### 3. "Fresh MOP" Scarcity Premium
We identified and tagged units that recently crossed their **5-year Minimum Occupation Period (MOP)**. These units often command a "scarcity premium" in the resale market.

### 4. The Storey Ratio Gambit
Implemented a relative height feature: `mid_storey / max_floor_lvl`. This captures the "Penthouse effect" where the top floor of a low-rise block is more valuable than the same floor in a high-rise tower.

## 🏗️ Model Architecture

We utilized a **Triple-Ensemble** strategy (LightGBM, XGBoost, CatBoost) with **Time-Weighted Training** to account for the rapid price drift in the Singapore property market (2019-2021).

```mermaid
graph TD
    A[Raw HDB Data] --> B[Preprocessing & Grab Merge]
    B --> C[Feature Engineering]
    C --> D[Hyper-Local Target Encoding]
    D --> E1[LightGBM]
    D --> E2[XGBoost]
    D --> E3[CatBoost]
    E1 --> F[Weighted Ensemble]
    E2 --> F
    E3 --> F
    F --> G[Final Prediction]
```

## 📁 Repository Structure

- `src/`: Core implementation scripts.
  - `final_ensemble_v15.py`: The high-performance ensemble model.
  - `lite_ensemble_v16.py`: A pruned, production-ready version for faster inference.
  - `feature_engineering_v12.py`: The core feature extraction logic.
- `data/`: Placeholder for competition data and external features.
  - `grab_grid_times_v2.csv`: Real-world commute data.
- `reports/`: Technical documentation and research logs.

## 🛠️ Setup & Usage

1. **Place Data**: Download `train.csv` and `test.csv` from the competition page and place them in the `data/` folder.
2. **Install Dependencies**:
   ```bash
   pip install pandas numpy lightgbm xgboost catboost scikit-learn
   ```
3. **Run Inference**:
   ```bash
   python src/final_ensemble_v15.py
   ```

## 🏆 Results
- **OOF RMSE**: 21,756 (V15 Gambit)
- **Public LB**: ~21,593 (V12 Gold Standard)

---
*Developed by Eve Count Team | 2026 Kaggle Challenge*
