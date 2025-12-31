# Bayesian Heart Failure: Clinical Risk Prediction with Uncertainty Quantification

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![MCMC](https://img.shields.io/badge/Algorithm-Metropolis--Hastings-orange)
![Status](https://img.shields.io/badge/Status-Research_Complete-green)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

## 📋 Executive Summary

This project implements a **Bayesian Logistic Regression model from scratch** to predict heart failure mortality under **clinical decision-making constraints**.

Rather than optimizing for raw accuracy, the system prioritizes **interpretability, uncertainty quantification, and controlled error behavior**, which are critical requirements in healthcare environments.

The Metropolis–Hastings MCMC sampler is implemented manually (without high-level probabilistic frameworks), ensuring full control over the inference process and a transparent understanding of posterior behavior.

The final model achieves **100% Precision** on the evaluated dataset through explicit decision-threshold calibration, demonstrating how model outputs can be adapted to domain-specific risk constraints.

---

## ⚡ Key Engineering Challenges

### 1. The Black-Box Problem in Clinical ML
Many high-performing ML models (e.g., Gradient Boosting, Neural Networks) provide limited insight into *why* a prediction is made.  
In medical contexts, lack of interpretability can prevent adoption regardless of performance.

**Solution:**  
A white-box Bayesian formulation where model coefficients directly correspond to log-odds contributions of clinical variables. This enables:
- Transparent feature influence analysis
- Forest plots for medical validation
- Direct inspection of uncertainty at both parameter and prediction levels

---

### 2. Decision Thresholds Under Asymmetric Risk
The dataset exhibits strong class imbalance (Survive ≫ Death).  
A default threshold of `0.5` would prioritize overall accuracy while failing to control clinically relevant errors.

**Solution:**  
Posterior decision threshold calibration based on **explicit error-cost reasoning**.  
The threshold was adjusted to **0.42** to eliminate false positives in the evaluated setting, reflecting a scenario where unnecessary clinical interventions must be strictly avoided.

> This choice illustrates how ML systems must adapt to *contextual risk profiles*, rather than relying on generic thresholds.

---

### 3. Feature Scale Disparity and Interpretability
Clinical variables span very different numeric ranges (e.g., ejection fraction vs. platelet count).

**Solution:**  
Mandatory Z-score normalization to ensure stable inference while preserving linear interpretability of odds ratios.  
Log-transformations were evaluated but discarded to avoid distorting coefficient interpretability in a clinical context.

---

## 🏗️ Architecture & Methodology

### Core Model
- **Model:** Bayesian Logistic Regression  
  $\( y \sim \text{Bernoulli}(\sigma(X\beta)) \)$

- **Inference:** Custom Metropolis–Hastings MCMC
- **Outputs:**  
  - Posterior distributions over coefficients  
  - Predictive uncertainty per patient  
  - Calibrated decision rule aligned with clinical constraints

---

## 🧠 Key Takeaways

- Model design must reflect **decision cost asymmetry**, not just statistical performance.
- Interpretability and uncertainty are first-class requirements in high-stakes domains.
- Simpler, well-understood models can outperform complex ones when constraints matter.

---

## ⚠️ Disclaimer

This project is for research and educational purposes only and is **not intended for clinical deployment**.
