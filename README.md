# Used-Car Data Quality & Wrangling Pipeline (DLBDSDQDW01)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Wrangling-150458?logo=pandas&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Imputation%20%26%20CV-F7931E?logo=scikit-learn&logoColor=white)
![Apache Parquet](https://img.shields.io/badge/PyArrow-Apache%20Parquet-50ABF1)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)

An end-to-end Python data quality auditing, structuring, cleansing, enrichment, and validation workflow applied to a noisy real-world Indian used-car marketplace dataset (`Car details v3.csv`, 8,128 rows × 13 columns).

Built for the **IU International University of Applied Sciences** module **DLBDSDQDW01 – Data Quality and Data Wrangling (Task 3: Tidy Up Your Data)**, following Rattenbury et al.'s (2017) **Raw → Refined → Production** workflow and Wickham's (2014) **Tidy Data** principles.

---

## Research Question & Hypotheses

> **Research Question:** *How strongly do vehicle age, usage, engine specifications, and ownership history explain used-car resale prices, and how much measurable data quality and modeling value does structured data tidying add?*

- **H₁:** Resale price is negatively associated with vehicle age (`car_age`).
- **H₂:** Resale price is negatively associated with cumulative usage (`km_driven`, `owner_rank`).
- **H₃:** Resale price is positively associated with engine performance (`max_power_bhp`, `torque_nm`, `engine_cc`).

---

## Repository Structure

```text
.
├── data/
│   └── raw/
│       └── Car details v3.csv          # Untouched raw Kaggle dataset (8,128 rows × 13 cols)
│
├── notebook/
│   └── task3_tidy_data.ipynb           # Complete 13-cell profiling, wrangling & evaluation notebook
│
├── old_results/                        # Archived reference outputs from the submitted paper
│   ├── cars_tidy.csv                   # Canonical tidied dataset (6,921 rows × 28 cols)
│   ├── cars_tidy.parquet               # Columnar Parquet export (86.6% smaller than CSV)
│   ├── fig1_raw_diagnostics.png        # Raw skewness & boxplot diagnostics
│   ├── fig2_price_transformations.png  # Sqrt vs. Log vs. Box-Cox comparison
│   └── fig3_value_added.png            # Before/after quality scorecard & OLS R² gains
│
├── requirements.txt                    # Python dependencies
├── gitignore                           # Lists local, cache, and secret files that shouldn't be committed to Git.
└── README.md                           # Project documentation
```

**Note on Fresh Outputs:** The `data/processed/` directory is intentionally omitted from version control. Running `notebook/task3_tidy_data.ipynb` generates fresh `cars_tidy.csv` and `cars_tidy.parquet` files automatically without modifying the archived reference outputs in `old_results/`.

---

## Dataset Provenance & Raw Data Quality

**Source:** Vehicle Dataset from CarDekho (`Car details v3.csv`) by Birla et al. (2020), published on Kaggle.

**Raw Dimensions:** 8,128 records × 13 attributes (UTF-8 CSV).

### Key Raw Quality Defects Discovered

- **Duplicate records:** 1,202 exact duplicate rows (14.79%).
- **Missing values:** 222 rows (2.73%) with block missingness across technical specifications, plus one hidden text null (`bhp` with no numeric value).
- **Unstructured numerical attributes:** 4 of 8 numeric attributes were embedded inside text strings (`mileage`, `engine`, `max_power`, and `torque`).
- **Mixed and incompatible units:** Mileage contained kmpl (7,819 records) and km/kg (88 records), while torque contained Nm (6,227 records) and kgm (480 records), creating an approximately 9.8× scale distortion.
- **Semantically impossible entries:** 17 records with `0.0 kmpl`, 6 records with `0.0 bhp`, a 2011 fourth-owner car with 1.0 km driven, a 2007 hatchback with 2,360,457 km driven, and 5 dealership demonstration vehicles labelled `"Test Drive Car"`.
- **Extreme right-skewness and outliers:** Selling-price skewness was 4.19 in the raw dataset and 5.44 after deduplication. `km_driven` had a skewness of 11.17.

---

## Notebook Walkthrough (13 Cells)

The notebook is organised into five stages, covering the complete data quality and wrangling workflow.

| Stage | Cells | Key Operations | Frameworks / Tools |
|---|---|---|---|
| **1. Raw Ingestion & Profiling** | 1–5 | UTF-8 ingestion; syntactic, semantic, and set-based profiling; Shapiro–Wilk normality tests; Pipino et al. (2002) baseline scorecard; Figure 1. | `pandas`, `scipy.stats`, `seaborn` |
| **2. Structuring & Semantic Cleansing** | 6–7 | Exact deduplication (8,128 → 6,926); regex extraction (brand, mileage value/unit, engine capacity, maximum power); custom torque parser (kgm × 9.80665 → Nm + `torque_max_rpm`); zero recoding; filtering 5 demonstration cars (→ 6,921); fuzzy brand spelling audit. | `re`, `rapidfuzz` |
| **3. Imputation & Outliers** | 8–9 | Side-by-side imputation benchmark (list-wise deletion vs. `SimpleImputer` median vs. `KNNImputer`, k = 5); retaining and flagging 106 luxury cars (`is_price_outlier`); 1st–99th percentile winsorisation of `km_driven` (5,000–239,890 km; skewness 11.77 → 1.00). | `scikit-learn`, `scipy.stats` |
| **4. Enrichment, Transforms & Storage** | 10–12 | Feature engineering (`car_age`, `km_per_year`, `power_per_cc`, `owner_rank`); `pd.cut` age cohorts; relational `merge()` with brand segment/origin table; `StandardScaler` / `MinMaxScaler` checks; square-root, log, and Box–Cox (λ = 0.061) transformation comparison (Figure 2); CSV vs. Apache Parquet benchmark. | `pandas`, `scipy.stats`, `pyarrow` |
| **5. Value-Added Validation** | 13 | Before-and-after quality scorecard; Spearman hypothesis tests (H₁–H₃); leakage-free 5-fold cross-validation OLS regression benchmark (in-fold KNN imputation and scaling); Figure 3. | `scikit-learn` (`Pipeline`, `KFold`) |

---

## Key Results

### 1. Data Quality Scorecard

*Pipino et al. (2002) – Ratio Metric*

| Quality Dimension | Before (%) | After (%) | Gain (percentage points) |
|---|---:|---:|---:|
| Completeness (no explicit or hidden nulls) | 97.27 | 100.00 | +2.73 |
| Uniqueness (non-duplicate rows) | 85.21 | 100.00 | +14.79 |
| Semantic Accuracy (plausible mileage, power, and kilometres) | 97.05 | 100.00 | +2.95 |
| Torque Unit Consistency (uniform Nm scale) | 92.84 | 100.00 | +7.16 |
| Syntactic Validity (numeric fields stored as numeric) | 50.00 | 100.00 | +50.00 |

### 2. Hypothesis Verification

*Spearman Rank Correlation with `selling_price`*

- **H₁ – Confirmed:** `car_age` (ρ = −0.705, p < 0.001).
- **H₂ – Confirmed:** `km_driven_capped` (ρ = −0.288, p < 0.001) and `owner_rank` (ρ = −0.397, p < 0.001).
- **H₃ – Confirmed:** `max_power_bhp` (ρ = +0.638), `torque_nm` (ρ = +0.605), and `engine_cc` (ρ = +0.482). All p < 0.001.

### 3. Downstream Analytical Payoff

*Leakage-Free 5-Fold Cross-Validated OLS Regression*

| Pipeline Stage | Target Scale | 5-Fold CV R² | RMSE | MAE |
|---|---|---:|---:|---:|
| **1. Raw Data (Numeric-Only Baseline)** | Raw INR | 0.1751 | 731,322 INR | 379,486 INR |
| **2. Tidied & Enriched (Parsed Specifications + Units)** | Raw INR | 0.6958 | 276,732 INR | 149,961 INR |
| **3. Tidied & Enriched + Log Target** | Log(INR) | 0.8377 | 0.3062 log-INR | 0.2301 log-INR |

**Error Reduction (Raw INR):** Data wrangling alone reduced RMSE by 62.2% and MAE by 60.5%, using the exact same linear model.

**Storage Efficiency (Unit 4.2):** Apache Parquet compressed the canonical 28-column table by 86.6% (1,642.9 KB CSV → 220.8 KB Parquet). However, CSV loading was faster (11.21 ms vs. 101.82 ms), owing to PyArrow decompression and conversion overhead at this small file size.

---

## Visual Highlights

### Figure 1: Raw Data Diagnostics (Skewness & Outliers)

![Raw Data Diagnostics](old_results/fig1_raw_diagnostics.png)

### Figure 2: Normality Transformations on Selling Price

![Selling Price Transformations](old_results/fig2_price_transformations.png)

### Figure 3: Before-and-After Quality & Regression Performance

![Value Added](old_results/fig3_value_added.png)

---

## How to Reproduce Locally
**Prerequisites**
* Python 3.13.x
* Visual Studio Code or another Jupyter-compatible environment
* The repository files

### 1. Download this Github repository folder and open it in Visual Studio Code

### 2. Create a Virtual Environment
Open the VS Code terminal:

Terminal → New Terminal

enter these commands one at a time:

```bash
python -m venv .venv
```

```bash
.venv\Scripts\activate
```

```bash
pip install -r requirements.txt
```

### 3. Open the Notebook

Open `notebook/task3_tidy_data.ipynb` in VS Code and select **Run All**.

Select the .venv(3.13.9)(Python 3.13.9).venv/Scripts/python.exe kernel.

All the notebook cells will be executed sequentially.

Fresh processed outputs will be saved automatically to:

```text
data/processed/cars_tidy.csv
data/processed/cars_tidy.parquet
```

Fresh figures will be saved inside `notebook/` without modifying the archived reference outputs in `old_results/`.

---

## Author

**[Kush Tripathi]**  
B.Sc. Data Science — IU International University of Applied Sciences
