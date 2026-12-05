import pandas as pd
from pathlib import Path

OUTPUT_DIR = Path(__file__).parent

comparison = pd.DataFrame([
    {
        "evaluation_set": "Validation",
        "model": "Logistic Regression",
        "threshold": 0.20,
        "accuracy": 0.7271,
        "precision": 0.4286,
        "recall": 0.8155,
        "f1_score": 0.5619,
        "business_cost_inr": 56400
    },
    {
        "evaluation_set": "Validation",
        "model": "Random Forest",
        "threshold": 0.30,
        "accuracy": 0.8000,
        "precision": 0.5241,
        "recall": 0.7379,
        "f1_score": 0.6129,
        "business_cost_inr": 53100
    },
    {
        "evaluation_set": "Test",
        "model": "Logistic Regression - Selected",
        "threshold": 0.20,
        "accuracy": 0.7521,
        "precision": 0.4574,
        "recall": 0.8350,
        "f1_score": 0.5911,
        "business_cost_inr": 51000
    },
    {
        "evaluation_set": "Test",
        "model": "Random Forest - Benchmark",
        "threshold": 0.30,
        "accuracy": 0.8000,
        "precision": 0.5248,
        "recall": 0.7184,
        "f1_score": 0.6066,
        "business_cost_inr": 54900
    },
    {
        "evaluation_set": "Test",
        "model": "No Action",
        "threshold": None,
        "accuracy": 0.7854,
        "precision": 0.0,
        "recall": 0.0,
        "f1_score": 0.0,
        "business_cost_inr": 123600
    },
    {
        "evaluation_set": "Test",
        "model": "Offer Everyone",
        "threshold": None,
        "accuracy": 0.2146,
        "precision": 0.2146,
        "recall": 1.0,
        "f1_score": 0.3534,
        "business_cost_inr": 113100
    }
])

file_path = OUTPUT_DIR / "model_comparison.csv"
comparison.to_csv(file_path, index=False)

print("=" * 65)
print("TATA PLAY - MODEL COMPARISON REPORT")
print("=" * 65)

print(comparison.to_string(index=False))

print("\nSelected production model: Logistic Regression")
print("Production threshold: 0.20")
print("Test business cost: INR 51,000")
print("\nComparison CSV saved successfully:")
print(file_path)
