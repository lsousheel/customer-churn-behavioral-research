# Iranian Churn source

Source: [UCI Machine Learning Repository, Iranian Churn (2020)](https://doi.org/10.24432/C5JW3Z).
License: [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/).
Downloaded November 28, 2026 from the [original UCI archive](https://archive.ics.uci.edu/static/public/563/iranian+churn+dataset.zip).

`iranian_churn.csv` is the original `Customer Churn.csv`, renamed without modifying its bytes.
SHA-256: `90d5fb6bd1630cd4de4b4d28fcf8b4cb92a8f6ab7484605b0799d47386f7dbe1`.
`uci_metadata.json` preserves the UCI API response used to interpret the fields.

The source describes company records with predictors aggregated over the first nine months and outcomes at month twelve. Individual dates are not supplied, so this ordering cannot be independently reconstructed. The file has no customer ID despite the variable notes mentioning one. Complains is binary, not a complaint count. Charge Amount is ordinal, not money. Its observed maximum is 10, beyond the documentation's stated 0–9 range.

The analysis normalizes spaces in headers in memory, retains original source rows, groups equal operational feature profiles across validation splits, and reports duplicate-removal sensitivity. Raw data are not merged with the project's other datasets. Do not treat these records as validated psychological measurements.
