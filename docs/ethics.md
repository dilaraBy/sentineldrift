# Ethics & Data Governance

## Data Provenance
- All review data sourced from publicly available datasets (e.g., Amazon reviews).
- No personally identifiable information (PII) is retained in processed data.

## Privacy
- Raw CSVs are excluded from version control (see `.gitignore`).
- Any user IDs or names are stripped during preprocessing.

## Bias & Fairness
- Sentiment models should be audited for demographic and linguistic bias before deployment.
- Results should not be used to make decisions about individual users.

## Transparency
- All model decisions are accompanied by aspect-level and token-level explanations.
- Change-point detections include confidence indicators and should be reviewed by a human analyst.
