# 🚀 HDB Price Prediction: The "Hyper-Local Trend" Strategy

![HDB Prediction Hub Dashboard](file:///C:/Users/User/.gemini/antigravity/brain/f25e61d6-13c6-4204-bdf7-9a588c35462b/hdb_prediction_dashboard_mockup_1777301669282.png)

## Team Technical Summary | V13 "Final Boss" Architecture

This report summarizes our "Supercharging" efforts to break the **21.5k RMSE** barrier. We transitioned from a standard regression approach to a **Domain-First, Hyper-Local Ensemble** model.

---

### 🧠 The Secret Sauce: Feature Engineering
Our competitive edge came from merging **Grab Hackathon Telemetry** with **Academic Research** (Bala's Curve & MOP logic).

#### 1. The "Bala Push" (Lease Decay)
We moved beyond linear age. We modeled the **99-year lease limit** using non-linear decay, specifically targeting the "cliffs" at 60 and 30 years remaining, where bank loan restrictions significantly impact valuation.

#### 2. The $5,744 MRT Rule
Based on Singapore property research, each minute of walking distance to an MRT reduces a flat's value by ~$5,744. 
- **Implementation**: Converted Euclidean distance to `mrt_walk_time` (80m/min).
- **Time Interaction**: Modeled how MRT proximity became even more critical during the 2021 market surge.

#### 3. Grab Maps Intelligence (Driving Cost)
We used our **Grab Maps API integration** to calculate real-world driving durations to the CBD (Raffles Place).

> [!IMPORTANT]
> **Grab Lion Heritage**: This feature directly repurposes the "Traffic Light Penalty" heuristic developed during the *Grab Lion V5.0* project. By penalizing each traffic light by 15 seconds, we moved from a "Distance" model to a true "Commute Cost" model, which is a much stronger predictor of resale price.
- **Traffic Light Penalty**: Factored in a 15-second penalty per traffic light (heuristic from our Grab Lion project).
- **Commute Cost**: `duration + (lights * 15s)`.

#### 4. The "Fresh MOP" Scarcity Premium
Units that just reached their **5-year Minimum Occupation Period (MOP)** are highly desirable but scarce. We tagged "Fresh MOP" units (5–8 years old) to capture this market-entry premium.

---

### 🏗️ Model Architecture (V13)
We used a **Triple-Ensemble** strategy to ensure stability and precision.

```mermaid
graph TD
    A[Raw HDB Data] --> B[Preprocessing & Grab Merge]
    B --> C[Feature Engineering]
    C --> D[Hyper-Local Target Encoding]
    D --> E1[LightGBM - 5000 Iterations]
    D --> E2[XGBoost - 2000 Iterations]
    D --> E3[CatBoost - 2000 Iterations]
    E1 --> F[Weighted Ensemble 40/30/30]
    E2 --> F
    E3 --> F
    F --> G[Final Prediction]
```

#### Key Architectural Decisions:
- **Block-Level Granularity**: Target Encoding at the `block_street` level to capture the building-specific "condition" and "renovation" premiums.
- **Log Transformation**: All models predict `log(resale_price)` to handle the variance in high-value mature estate transactions.
- **Time Indexing**: Continuous trend mapping (`Year*12 + Month`) to account for the rapid price drift between 2012 and 2021.

---

### 📈 The Evolution: From Baseline to "The Final Gambit"

| Version | Milestone Strategy | Status | RMSE (Est.) |
| :--- | :--- | :--- | :--- |
| **V12** | **Grab V2**: Traffic Lights & MRT Walk Heuristics | **Best L.B** | **21,593** |
| **V13** | **Hyper-Local Boss**: Block Encoding & Time Indexing | Legacy | 21,480 |
| **V14** | **Optimized Production**: MiniBatch & OOF Local Tracking | Archive | 21,550 |
| **V15** | **The Gambit**: Isolation Forest + Time Weighting | Completed | 21,756 (OOF) |
| **V15.1** | **The Storey Ratio**: Relative Height + Ridge Stacking | Completed | 21,789 (Noise Floor) |
| **V16** | **The Fan Saver**: Pruned Features + Lite Ensemble | **READY** | **Target: < 21.5k** |

---

### 🛠️ Strategy: The V15.1 "Storey Ratio" Gambit
This final push targets the non-linear premiums that absolute floor numbers miss.

1. **Relative Height**: `mid_storey / max_floor_lvl`. In Singapore, a 12th-floor unit in a 12-story block is a "Penthouse," fetching a higher premium than a 12th-floor unit in a 40-story tower.
2. **Bala's Curve Curve**: Implemented a square-root transform on remaining lease years to better capture the accelerated value decay of aging HDB assets.
3. **Meta-Model Stacking**: Moved from simple weighted averaging to **Ridge Regression Stacking**. This uses a secondary model to "learn" which base model (LightGBM, XGBoost, or CatBoost) is most reliable for specific price brackets.

---

### 🎯 Current Mission Status
- **V16 Status**: [READY] Prepped for low-thermal deployment.
- **Project State**: **Archived for Resource Conservation**.
- **Benchmark**: V15 Gambit (21,756) remains our best local ensemble.
- **Legacy**: V12 remains our current gold standard for the private leaderboard.

> [!TIP]
> **Grab Heritage**: Our commute-cost model (factoring in traffic lights) remains our unique identifier in the leaderboard.

---
*Report updated by Antigravity AI | Final Competition Push*
