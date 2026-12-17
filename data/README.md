# Data

This project uses a Telco customer churn dataset.

| Property | Value |
|---|---|
| File name | `WA_Fn-UseC_-Telco-Customer-Churn.csv` |
| Location | `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv` |
| Rows | 7,043 (plus header) |
| Columns | 21 |
| SHA-256 | `88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a` |

Source: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
File: WA_Fn-UseC_-Telco-Customer-Churn.csv (7,043 rows, 21 columns)
SHA-256 verified against the Kaggle download: 88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a

Place the CSV at the location above. Training records its SHA-256 in
`outputs/models/model_metadata.json`; a file with a different hash causes a retrain.

The CSV is not committed (`data/raw/` is in `.gitignore`).
