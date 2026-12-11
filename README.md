# Used Car Price Prediction — End-to-End Machine Learning Pipeline

An end-to-end machine learning regression pipeline and interactive prediction interface designed to estimate the fair market value of used vehicles based on real-world listing data.

---

## 💡 Motivation & Problem Statement

Pricing a used car accurately is a common challenge in the automotive market. Sellers frequently encounter skepticism when their listing is priced too low (*"Is there a hidden mechanical issue?"*) or pushback when it is priced too high (*"Why is it so expensive compared to similar listings?"*).

The inspiration for this project came from a real-world experience: while my older sister was shopping for a car a few months ago, she came across a listing priced roughly **200,000 TRY below its actual market value**. When contacted, the seller explained that they had not been following current market trends and simply wanted to sell the vehicle quickly to upgrade to a newer model. While this worked in my sister's favor as a buyer, it raised an important question: *How many sellers unknowingly underprice their vehicles due to information asymmetry—and conversely, how many buyers risk overpaying without an objective pricing benchmark?*

Although major automotive platforms (such as *arabam.com*) already offer automated valuation tools where users input vehicle specifications to get an estimated price, I wanted to explore how I could build a similar valuation engine from scratch using my own data preprocessing, feature engineering, and machine learning workflows.

---

## 📊 Dataset Overview

This project uses real-world used car listing data sourced from Kaggle (`arabam.com` dataset).  
To keep the repository lightweight, the raw CSV file is not tracked in Git. Please refer to [`dataset/README.md`](dataset/README.md) for direct download instructions and dataset structure details.

* **Initial Raw Records:** 2,450 listings
* **Cleaned & Validated Records:** 2,388 listings (after removing duplicates, corrupted entries, and extreme outliers)

---

## ⚙️ Methodology & Pipeline Architecture

To prevent data leakage and ensure reproducibility, all preprocessing and modeling steps are encapsulated within a **Scikit-Learn Pipeline**:

1. **Data Cleaning & Text Parsing:**
   * Extracted structured categorical features (brand, series/model, fuel type, transmission) from raw listing text.
   * Standardized numerical columns by stripping unit strings and handling missing or inconsistent entries.
2. **Feature Engineering:**
   * **`yas` (Vehicle Age):** Derived from the manufacturing year to capture depreciation directly.
   * **`log_km` (Log-Transformed Mileage):** Applied logarithmic transformation to mileage to address right-skewness and stabilize variance.
3. **Encoding & Scaling:**
   * Applied **One-Hot Encoding** for categorical features and feature scaling for numerical inputs inside the pipeline.
4. **Model Benchmarking:**
   * Evaluated four models under the same train/test split protocol using **MAE**, **RMSE**, and **R^2**:
     * `Dummy Regressor` (Baseline)
     * `Linear Regression`
     * `Decision Tree Regressor`
     * `Random Forest Regressor` (**Selected Best Model**)

---

## 📈 Key Results & Findings

* **Best Performing Model:** **Random Forest Regressor** achieved the lowest MAE/RMSE and highest $R^2$ score, successfully capturing non-linear interactions between vehicle age, mileage, and brand/model segments.
* **Actual vs. Predicted Alignment (y = x):** Predictions cluster tightly around the ideal $y = x$ diagonal, particularly in the high-volume mid-range market segment. Slight variance increases appear only in the ultra-luxury segment due to limited sample density.
* **Top Price Drivers:** Feature importance analysis identified **vehicle age (`yas`)**, **log-mileage (`log_km`)**, **brand/model segment**, and **transmission/fuel type** as the dominant predictors of market price.
* **Interactive Inference:** Integrated the trained pipeline into a live user interface capable of generating instant price estimates from user-provided vehicle specifications.

---

## 🛠️ Tech Stack

* **Language:** Python 3
* **Data Manipulation & Analysis:** Pandas, NumPy
* **Machine Learning:** Scikit-Learn
* **Visualization:** Matplotlib, Seaborn
* **Environment:** Google Colab / Jupyter Notebook

---

## 🚀 Getting Started

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/falcon326/used-car-price-prediction.git](https://github.com/falcon326/used-car-price-prediction.git)
   cd used-car-price-prediction

2. **Download the dataset:**
Follow the instructions in dataset/README.md to download the dataset from Kaggle and place it inside the dataset/ directory.

3. **Run the notebook:**
Open ikinci_el_arac_fiyat_tahmini.ipynb in Jupyter Notebook or Google Colab and execute the cells sequentially.
