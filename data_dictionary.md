# Data Dictionary – Simulated Malaysian Loan Applicants (`simulated_malaysian_loans.csv`)

- **Rows:** 1,500
- **Columns:** 15
- **Target Variable:** `default` (`Yes`: 366 rows / 24.40%, `No`: 1,134 rows / 75.60%)
- **Random Seed:** `42`
- **Data Leakage Safeguard:** `applicant_note` is generated exclusively from borrower profile attributes (`age`, `state`, `employment_type`, `employment_years`, `monthly_income_myr`, `loan_amount_myr`, `loan_purpose`, `credit_score`, `debt_to_income_ratio`, `num_existing_loans`, `past_late_payments`). The `default` label is never used during note generation.

## Column Specifications

| Column | Data Type | Range / Allowed Values | Meaning | Missing / Outliers |
| :--- | :--- | :--- | :--- | :--- |
| `applicant_id` | String | `MYL-0001` to `MYL-1500` | Unique borrower identifier | 0 missing |
| `age` | Integer | 21–65 | Applicant age in years | 0 missing |
| `state` | Categorical | Selangor, Kuala Lumpur, Johor, Penang, Sarawak, Sabah, Perak, Negeri Sembilan, Kedah, Pahang, Melaka, Kelantan, Terengganu, Putrajaya | Malaysian state or federal territory of residence | 0 missing |
| `employment_type` | Categorical | Salaried (Private), Government, Self-Employed, Gig/Contract, Unemployed | Primary employment category | 0 missing |
| `employment_years` | Float | 0.0–35.0 | Years in current employment or business | 53 missing (3.53%) |
| `monthly_income_myr` | Float | RM 1,500–28,000 (base); RM 35,000–85,000 (outliers) | Gross monthly income in Malaysian Ringgit (MYR) | 51 missing (3.40%); 22 high-income outliers |
| `loan_amount_myr` | Float | RM 3,000–150,000 | Requested loan principal in MYR | 0 missing |
| `loan_tenure_months` | Integer | 12, 24, 36, 48, 60, 84 | Repayment period in months | 0 missing |
| `loan_purpose` | Categorical | Personal, Debt Consolidation, Business Capital, Home Renovation, Vehicle, Education, Medical | Stated purpose of financing | 0 missing |
| `credit_score` | Float | 300–850 | CTOS-style creditworthiness score | 45 missing (3.00%) |
| `debt_to_income_ratio` | Float | 0.050–0.880 (base); 0.950–1.450 (outliers) | Monthly debt obligations divided by monthly income | 33 missing (2.20%); 18 extreme outliers |
| `num_existing_loans` | Integer | 0–6 | Number of active credit facilities | 0 missing |
| `past_late_payments` | Integer | 0–8 | Count of historical late repayments | 0 missing |
| `applicant_note` | Text | 2–3 sentences | Short applicant-written financing note for LLM/SLM feature extraction (sentiment, risk level, customer segment) | 0 missing |
| `default` | Categorical | `Yes`, `No` | Target label indicating whether the borrower defaulted | 0 missing (24.40% `Yes`) |

## AI Usage Disclosure Notes (For Option 2)

- **Tool Used:** Gemini (GenAI assistant)
- **Usage:** Suggested realistic Malaysian banking ranges (income by state/employment, CTOS credit score bounds, loan tenures), designed the probabilistic log-odds + noise target formula, and authored profile-conditioned applicant note templates without target leakage.
