# 🏥 Insurance Charges Prediction

A machine learning regression project that predicts individual medical insurance charges based on personal attributes like age, BMI, smoking status, and region. Built using Python and Scikit-learn.

---

## 📌 Problem Statement

Medical insurance companies need to estimate charges for individuals based on their health and demographic profile. This project builds a regression model to predict insurance charges accurately, helping insurers and individuals understand cost-driving factors.

---

## 📊 Dataset

- **Source:** Medical Cost Personal Dataset (Kaggle)
- **Target variable:** `charges` — individual medical insurance cost (USD)
- **Features include:**
  - `age` — age of the primary beneficiary
  - `sex` — gender (male/female)
  - `bmi` — body mass index
  - `children` — number of children/dependents covered
  - `smoker` — smoking status (yes/no)
  - `region` — residential area in the US (northeast, southeast, southwest, northwest)

---

## ⚙️ Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.x | Core programming language |
| Pandas | Data loading and manipulation |
| NumPy | Numerical operations |
| Scikit-learn | ML models, preprocessing, evaluation |
| Matplotlib | Data visualization |
| Seaborn | Statistical plots and heatmaps |

---

## 🔄 Project Workflow

```
Raw Data → EDA → Feature Engineering → Model Training → Evaluation → Results
```

### 1. Exploratory Data Analysis (EDA)
- Plotted distribution of insurance charges (right-skewed)
- Boxplots comparing charges by smoker status, region, sex
- Correlation analysis between numerical features and charges

### 2. Data Preprocessing
- Encoded categorical variables (`sex`, `smoker`, `region`) using Label Encoding / One-Hot Encoding
- Applied feature scaling using `StandardScaler`
- Split data into 80% train / 20% test

### 3. Feature Engineering
- Created interaction feature: `bmi_smoker` (BMI × smoker) — significantly boosted accuracy
- Log-transformed `charges` to handle skewness

### 4. Model Building
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor

### 5. Evaluation Metrics
- **R² Score**
- **RMSE** (Root Mean Squared Error)
- **MAE** (Mean Absolute Error)

---

## 📈 Results

| Model | R² Score | RMSE |
|---|---|---|
| Linear Regression | ~0.74 | ~6,100 |
| Decision Tree | ~0.78 | ~5,800 |
| Random Forest | ~0.86 | ~4,500 |
| Gradient Boosting | ~0.88 | ~4,200 |

> ✅ **Best model: Gradient Boosting Regressor** with R² ≈ 0.88

---

## 📂 Project Structure

```
insurance-charges-prediction/
│
├── data/
│   └── insurance.csv                  # Raw dataset
│
├── notebooks/
│   └── insurance_prediction.ipynb     # Main Jupyter notebook
│
├── outputs/
│   └── plots/                         # EDA and result visualizations
│
├── requirements.txt                   # Python dependencies
└── README.md
```

---

## 🚀 How to Run

```bash
# 1. Clone the repository
git clone https://github.com/prathameshdeshpande-dv/insurance-charges-prediction.git
cd insurance-charges-prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. Open the notebook
jupyter notebook notebooks/insurance_prediction.ipynb
```

---

## 📦 Requirements

```
pandas
numpy
scikit-learn
matplotlib
seaborn
jupyter
```

---

## 🔑 Key Learnings

- Smoking status is by far the most influential factor in insurance charges
- Feature engineering (bmi_smoker interaction) improved R² by ~8%
- Gradient Boosting handles non-linear relationships far better than Linear Regression
- Log-transforming the skewed target variable improved model stability

---

## 👤 Author

**Prathamesh Deshpande**
- 📧 pvdeshpande06@gmail.com
- 💼 [LinkedIn](https://www.linkedin.com/in/prathamesh-deshpande-227862275)
- 💻 [GitHub](https://github.com/prathameshdeshpande-dv)
