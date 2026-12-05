# Tata Play Retention Co-pilot

## Overview

Tata Play Retention Co-pilot is a data analytics and Generative AI project designed to identify subscribers who are likely to churn and support customer retention.

The project combines:
- Data cleaning and SQL analysis
- Machine learning-based churn prediction
- Customer segmentation and retention prioritization
- LLM-based support ticket extraction and classification
- Retrieval-Augmented Generation (RAG) for policy-based answers
- Automated retention briefs

## Reproduce

Run the following commands from the project root directory.

### 1. Create and activate the virtual environment

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 3. Generate the project data

```powershell
python generate_data.py
```

### 4. Part A - Clean data and run SQL

```powershell
python clean_data.py
python run_sql.py
```

### 5. Part B - Train the churn prediction model

```powershell
python train_churn_model.py
```

### 6. Part C - Customer segmentation and retention prioritization

```powershell
python partc\part_c_analysis.py
```

### 7. Part D - Support Copilot

```powershell
python extract_tickets.py
python classify_tickets.py
python rag_policy_assistant.py
python copilot.py
```

## Part A - Data Preparation and SQL Analysis

Part A covers data generation, data cleaning, database creation and SQL analysis.

- Generated subscriber, recharge, ticket and policy data.
- Cleaned subscriber and recharge records.
- Created a SQLite database.
- Prepared SQL queries for business analysis.

**Cleaned data:**
- Subscribers: 2,400
- Recharge records: 12,985
- Support tickets: 150

**Deliverables:**
- `parta/data/clean/subscribers.csv`
- `parta/data/clean/recharges.csv`
- `parta/data/clean/plans.csv`
- `parta/data/tataplay.db`
- `parta/sql/queries.sql`

## Part B - Churn Prediction

Part B uses machine learning to predict subscribers who are likely to churn.

The workflow includes:
- Feature engineering
- Training, validation and test splitting
- Leakage experiment
- Model comparison and selection
- Threshold selection
- Business cost evaluation

**Selected model:** Random Forest

**Test results:**

| Metric | Result |
|---|---:|
| Accuracy | 80.00% |
| Precision | 52.48% |
| Recall | 71.84% |
| F1-score | 60.66% |
| Business cost | â‚¹54,900 |

**Business impact:**
- No-action baseline cost: â‚¹1,23,600
- Offer-everyone baseline cost: â‚¹1,13,100
- Model-based cost: â‚¹54,900
- Savings against no action: â‚¹68,700

**Deliverables:**
- `partb/outputs/churn_model.joblib`
- `partb/outputs/test_scores.csv`

## Part C - Customer Segmentation and Retention Prioritization

Part C groups subscribers into meaningful customer segments and identifies the highest-priority subscribers for retention.

**Customer segments:**

| Segment | Subscribers |
|---|---:|
| Value Seekers | 593 |
| At-Risk | 784 |
| Loyal Regulars | 543 |
| Premium | 480 |
| **Total** | **2,400** |

The retention priority analysis selects the 15 subscribers with the highest estimated revenue at risk.

**Deliverables:**
- `partc/outputs/segments.csv`
- `partc/outputs/retention_priority.csv`

## Part D - Support Copilot: Prompts, Validation, Retrieval and Retention Briefs

Part D combines structured LLM extraction, ticket classification, policy retrieval and retention brief generation.

### Ticket extraction

- Total tickets: 150
- Valid extractions: 146
- Invalid extractions: 4
- Multiple attempts: 32

Output: `partd/outputs/ticket_extractions.jsonl`

### Ticket classification

| Method | Correct predictions | Accuracy |
|---|---:|---:|
| Weak baseline | 0/146 | 0% |
| Zero-shot | 123/146 | 84.25% |
| Few-shot | 142/146 | 97.26% |

Output: `partd/outputs/ticket_classification.csv`

### RAG policy evaluation

The policy assistant retrieves information from five policy documents.

| Evaluation | Result |
|---|---:|
| Top-1 retrieval accuracy | 91.67% |
| Top-3 retrieval accuracy | 100% |
| Keyword baseline | 75% |

The evaluation also identified grounding limitations, particularly when answering questions that cannot be answered from the available policies.

Output: `partd/outputs/rag_eval.csv`

### Retention briefs

The Copilot combines subscriber information, churn predictions, customer segments and policy context to prepare retention briefs.

Output: `partd/outputs/retention_briefs.jsonl`

## Limitations and Next Steps

- The project uses generated data rather than live subscriber data.
- The churn model requires further validation on real-world data.
- The RAG system needs stronger grounding and improved handling of unanswerable questions.
- The Copilot currently has a probability mismatch assertion that needs to be resolved.
- Future improvements include production deployment, monitoring, improved retrieval and integration with live customer support systems.
### SQLite Database (`parta/data/tataplay.db`)

The project uses SQLite to store the cleaned Tata Play datasets.

The database contains three tables:
- `subscribers` – cleaned subscriber information.
- `recharges` – cleaned recharge transaction records.
- `plans` – subscription plan details.

The `.db` file is a binary database file and cannot be previewed directly on GitHub. Download it and open it using DB Browser for SQLite to inspect the tables and records.


### Trained ML Model (`partb/outputs/churn_model.joblib`)

The trained Scikit-learn machine-learning pipeline is saved in Joblib format for reuse without retraining.

The model includes preprocessing and the Random Forest classifier used to predict subscriber churn probabilities.

The `.joblib` file is a binary model artifact and cannot be previewed directly on GitHub. Download it and load it using Python and Joblib to verify the trained pipeline.


