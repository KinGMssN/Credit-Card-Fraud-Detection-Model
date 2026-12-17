<div align="center">

<img src="assets/hero.svg" alt="Animated credit card scan and transaction stream" width="100%"/>

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Logistic_Regression-F7931E?logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-data-150458?logo=pandas&logoColor=white)
![Colab](https://img.shields.io/badge/Google_Colab-notebook-F9AB00?logo=googlecolab&logoColor=white)
![Test accuracy](https://img.shields.io/badge/Test_accuracy-92.9%25-A3E635)

### 💳 Can a model spot the one fraudulent transaction hiding among thousands?

**A binary classifier that labels credit card transactions as Legit or Fraud, trained on a balanced sample of a highly imbalanced dataset.**

[📖 Overview](#-overview) • [📊 Dataset](#-dataset) • [🔬 Insights](#-exploratory-data-analysis) • [🧠 Model](#-model--results) • [🚧 Limitations](#-limitations) • [🔭 Future Scope](#-future-scope)

</div>

---

## 📖 Overview

Fraud is rare, so a model that says "legit" every time would look almost perfect and catch nothing. This notebook deals with that by **undersampling**: it keeps every fraud case and an equal-sized random sample of legitimate transactions, then trains a **Logistic Regression** model on the balanced data.

<p align="center">
  <img src="assets/pipeline.svg" alt="Project pipeline" width="100%"/>
</p>

## 📊 Dataset

`creditcard.csv`: card transactions by European cardholders over two days in September 2013, from the [Kaggle Credit Card Fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).

| Property | Value |
|---|---|
| 📐 Shape | 284,807 rows × 31 columns |
| 🕳️ Missing values | None |
| 🎯 Target | `Class`: `0` legit, `1` fraud |
| 🔢 Features | `Time`, `Amount`, and `V1`-`V28` (anonymised components, so their meaning is hidden) |

## 🔬 Exploratory Data Analysis

### Fraud is extremely rare

<p align="center">
  <img src="assets/imbalance.svg" alt="Class imbalance and undersampling" width="100%"/>
</p>

Only **492 of 284,807** transactions (0.17%) are fraud. The notebook keeps all 492 and draws 492 random legitimate ones, giving a balanced **984-row** dataset.

### How fraud differs from legit

<p align="center">
  <img src="assets/insights.svg" alt="Legit vs fraud amount and V1 V2 averages" width="100%"/>
</p>

- 💶 Fraud has a lower **median** amount (9.25 vs 22.00) but a higher **mean** (122.21 vs 88.29).
- 📉 The anonymised features separate the classes clearly: on average `V1` is −4.77 for fraud and about 0 for legit, and `V2` is +3.62 against about 0.

## 🧠 Model & Results

```python
X = new_dataset.drop(columns='Class', axis=1)
Y = new_dataset['Class']

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, stratify=Y, random_state=2)
model = LogisticRegression()
model.fit(X_train, Y_train)
```

| Set | Transactions |
|---|:---:|
| 🏋️ Training | 787 |
| 🧪 Testing | 197 |

<p align="center">
  <img src="assets/results.svg" alt="Accuracy results" width="100%"/>
</p>

| Metric | Score |
|---|:---:|
| 🏋️ Training accuracy | **0.9466** (94.66%) |
| 🧪 Test accuracy | **0.9289** (92.89%) |

On a 50/50 test set, guessing would score about 50%, so 92.9% shows the model picks up real signal.

## 📁 Project Structure

```
.
├── Credit_Card_Fraud_Detection.ipynb   # full workflow
├── creditcard.csv                      # dataset (download separately)
├── assets/                             # SVG graphics used in this README
└── README.md
```

## 🔧 Getting Started

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
pip install numpy pandas scikit-learn jupyter
jupyter notebook Credit_Card_Fraud_Detection.ipynb
```

Download `creditcard.csv` from Kaggle into the project folder and change the Colab path:

```python
credit_data = pd.read_csv('creditcard.csv')   # was '/content/creditcard.csv'
```

## 🚧 Limitations

- **Only tested on balanced data.** Real traffic is about 0.17% fraud. Even a small false-alarm rate would flag many legitimate transactions, and 92.9% accuracy on a 50/50 set does not show that.
- **Accuracy alone is not enough for fraud.** Precision, recall and a confusion matrix show how many frauds are caught and how many alarms are false.
- **Undersampling discards 99.8% of legitimate data** (284,315 down to 492). The sample is random with no fixed seed, so results change between runs.
- **Features are not scaled.** The notebook shows a `lbfgs failed to converge` warning; scaling the data or raising `max_iter` would fix it.
- **Small test set (197).** One transaction is worth about 0.5 points.

## 🔭 Future Scope

- Scale the features and report precision, recall, F1, ROC-AUC and a precision-recall curve.
- Evaluate on a held-out set that keeps the real 0.17% fraud rate.
- Compare `class_weight='balanced'`, SMOTE and tree models (Random Forest, XGBoost) with undersampling.
- Use cross-validation and fix a random seed for the sampling.

## 📚 Acknowledgements

Dataset collected and analysed by Worldline and the Machine Learning Group of ULB (Université Libre de Bruxelles), shared on Kaggle. Built with scikit-learn, pandas and NumPy.

<div align="center">

💳 If you found this project useful, please give it a ⭐

</div>
