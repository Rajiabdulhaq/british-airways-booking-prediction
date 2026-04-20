# ✈️ British Airways — Customer Booking Prediction

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikit-learn)
![Forage](https://img.shields.io/badge/British%20Airways-Forage%20Simulation-005EB8)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

> Predictive modelling project completed as part of the **British Airways Data Science Job Simulation** on Forage.

---

## 📌 Project Overview

British Airways operates in a highly competitive market where understanding customer behaviour is critical. In this project, I built a machine learning model to predict whether a customer will **complete a flight booking**, based on their search and purchase behaviour.

Only **~15% of customers** in the dataset complete a booking — making this an imbalanced classification problem that requires careful handling.

---

## 🗂️ Dataset

| Property | Detail |
|----------|--------|
| Records | 50,000 customer booking entries |
| Features | 14 original + engineered features |
| Target | `booking_complete` (1 = completed, 0 = not completed) |
| Source | British Airways via Forage |

**Key columns:**
- `purchase_lead` — days between booking and flight
- `length_of_stay` — duration of trip
- `flight_duration` — length of flight in hours
- `booking_origin` — country where booking was made
- `route` — flight route code
- `wants_extra_baggage`, `wants_preferred_seat`, `wants_in_flight_meals` — add-on preferences
- `sales_channel` — Internet or Mobile

---

## 🔧 Project Workflow

```
Data Loading → EDA → Feature Engineering → Model Training → Evaluation → Interpretation
```

### 1. 🔍 Exploratory Data Analysis
- Class imbalance check (15% booking completion rate)
- Distribution analysis of numeric features (skewness, outliers)
- Booking rate by categorical features (origin, channel, trip type)
- Correlation matrix analysis

### 2. ⚙️ Feature Engineering
New features created to improve model performance:

| Feature | Description |
|---------|-------------|
| `total_extras` | Sum of all add-on services selected (0–3) |
| `is_group_booking` | 1 if more than 1 passenger, else 0 |
| `lead_category` | `purchase_lead` binned into behavioural groups |
| `time_of_day` | `flight_hour` grouped into morning/afternoon/evening/night |

- Outlier capping on `length_of_stay` (clipped at 90 days)
- Label encoding of all categorical variables

### 3. 🤖 Model Training
- **Algorithm:** Random Forest Classifier
- `class_weight='balanced'` to handle the 15/85 class imbalance
- `max_depth=10` and `min_samples_leaf=20` to prevent overfitting

### 4. 📊 Evaluation
- **5-Fold Stratified Cross-Validation** (StratifiedKFold ensures each fold preserves class balance)
- Multiple metrics reported to give a full picture of performance

---

## 📈 Results

| Metric | Score |
|--------|-------|
| **ROC-AUC** (5-fold CV) | **0.768 ± 0.004** |
| **F1 Score** (5-fold CV) | **0.415 ± 0.004** |
| Precision (Booked class) | 0.30 |
| Recall (Booked class) | 0.74 |
| Test Accuracy | 0.70 |

> **ROC-AUC of 0.768** means the model correctly ranks a booker above a non-booker 77% of the time — well above random guessing (0.5).

---

## 🔑 Key Findings

1. **`booking_origin` is the dominant predictor** (~42% feature importance) — where a customer books from is the single strongest signal
2. **`route` and `length_of_stay`** are the next most influential features
3. **`trip_type` and `is_group_booking`** contribute very little predictive value
4. High recall (74%) on the booked class means the model catches most actual bookings — useful for targeted marketing campaigns
5. The **StratifiedKFold** fix was critical — regular KFold gave misleading ROC-AUC of 0.388 due to class imbalance in folds

---

## 🛠️ Tech Stack

- **Python 3.10**
- `pandas` — data manipulation
- `numpy` — numerical operations
- `matplotlib` & `seaborn` — visualisation
- `scikit-learn` — machine learning & evaluation

---

## 🚀 How to Run

1. Clone the repository:
```bash
git clone https://github.com/Rajiabdulhaq/british-airways-booking-prediction.git
cd british-airways-booking-prediction
```

2. Install dependencies:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

3. Add the dataset:
   - Download `customer_booking.csv` from the [Forage British Airways simulation](https://www.theforage.com/simulations/british-airways/data-science-yqoz)
   - Place it in the root folder of the project

4. Open and run the notebook:
```bash
jupyter notebook BA_Customer_Booking_Prediction.ipynb
```

---

## 📁 Repository Structure

```
british-airways-booking-prediction/
│
├── BA_Customer_Booking_Prediction.ipynb   # Main analysis notebook
├── README.md                              # Project documentation
└── .gitignore                             # Excludes data files and env folders
```

---

## 🏅 Certificate

This project was completed as part of the **British Airways Data Science Job Simulation** on Forage (April 2026).

---

## 👤 Author

**Abdulhaq Raji**
[LinkedIn](https://www.linkedin.com/in/your-linkedin-url) | [GitHub](https://github.com/Rajiabdulhaq)
