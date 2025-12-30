# Bayesian Heart Failure: Clinical Risk Prediction with Uncertainty Quantification

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![MCMC](https://img.shields.io/badge/Algorithm-Metropolis--Hastings-orange)
![Status](https://img.shields.io/badge/Status-Research_Complete-green)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

## 📋 Executive Summary

This project implements a **Bayesian Logistic Regression** model from scratch to predict heart failure mortality. Unlike "black-box" approaches, this system prioritizes **clinical interpretability** and **uncertainty quantification**.

By implementing the Metropolis-Hastings MCMC sampler manually (without relying on high-level probabilistic frameworks), the solution demonstrates a deep understanding of statistical learning mechanics. The final model achieves **100% Precision** with a calibrated decision threshold, ensuring zero false alarms in a critical healthcare context.

## ⚡ Key Engineering Challenges

### 1. The "Black Box" Problem in Medicine
Standard ML models (like XGBoost or Neural Nets) often lack transparency. In clinical settings, understanding *why* a decision was made is as critical as accuracy.
* **Solution:** A white-box Bayesian approach where coefficients ($\beta$) map directly to biological features (Log-Odds), allowing for the generation of Forest Plots for medical validation.

### 2. Imbalanced Data & Decision Thresholds
The dataset presented a significant class imbalance (Survive > Death). A standard threshold of `0.5` would bias the model towards the majority class.
* **Solution:** Posterior decision threshold calibration. The threshold was lowered to **0.42** to optimize the Recall/Precision trade-off, acknowledging that missing a fatal case (False Negative) is riskier than a false alarm.

### 3. Feature Scale Disparity
Clinical variables range from percentages (Ejection Fraction) to hundreds of thousands (Platelets).
* **Solution:** Mandatory Z-score normalization. Log-transforms were evaluated but discarded to preserve the direct linear interpretability of the odds ratios.

## 🏗️ Architecture & Methodology

### Core Algorithm
* **Model:** Bayesian Logistic Regression ($y \sim Bernoulli(\sigma(X\beta))$).
* **Inference:** Metropolis-Hastings Markov Chain Monte Carlo (MCMC).
* **Priors:** Weakly informative Priors ($Normal(0, \sigma=10)$) were selected. Stronger priors ($\sigma=1-2$) were experimentally rejected as they caused excessive shrinkage (underfitting) and recall loss.

### Feature Selection Strategy
Principal Component Analysis (PCA) was evaluated to reduce dimensionality but **rejected**.
* *Reasoning:* While PCA reduces noise, it destroys the semantic meaning of features (e.g., "Age" becomes "Principal Component 1"). In a medical support system, retaining the original semantic axes is non-negotiable for doctor trust.

## 📊 Performance & Results

The model was validated using 40,000 MCMC iterations with a 10% burn-in period.

| Metric | Value | Clinical Interpretation |
| :--- | :--- | :--- |
| **Accuracy** | 83.3% | Robust overall classification. |
| **Precision** | **1.00** | **Zero False Positives.** Every patient flagged as "High Risk" was correctly identified. |
| **Recall** | 0.58 | Detects ~58% of fatal cases. The trade-off accepts some missed cases to guarantee high certainty in flagged ones. |
| **F1-Score** | 0.74 | Balanced performance given the dataset size. |
| **ROC-AUC** | 0.79 | Good separability between classes. |

### Inference Visualization
*Confusion Matrix at Threshold 0.42:*

| | Predicted: Survive | Predicted: Death |
| :--- | :---: | :---: |
| **Actual: Survive** | 18 (TN) | **0 (FP)** |
| **Actual: Death** | 5 (FN) | 7 (TP) |

*> Note: The model successfully minimizes "False Alarms" (False Positives), preventing resource waste on healthy patients.*

## 📉 Visual Analysis

### Trace Plots (MCMC Convergence)
The custom Metropolis-Hastings sampler showed healthy mixing with a proposal width of `0.1`, achieving an acceptance rate of ~28.7%.

*(Place your `trace_plots.png` here - from Figure 3 of the PDF)*

### Feature Influence (Forest Plot)
The Bayesian approach allows us to visualize the probability distribution of each coefficient:
* **Risk Factors (+):** Serum Creatinine, Age.
* **Protective Factors (-):** Time (Follow-up), Ejection Fraction.

*(Place your `forest_plot.png` here - from Figure 6 of the PDF)*

## 🚀 Usage

```bash
# Clone the repository
git clone [https://github.com/yourusername/bayesian-heart-failure.git](https://github.com/yourusername/bayesian-heart-failure.git)

# Install dependencies
pip install -r requirements.txt

# Run the training pipeline (includes MCMC sampling)
python src/train.py --iterations 40000 --proposal 0.1
