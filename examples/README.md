# Synthetic CSV Templates

These CSV files contain synthetic, non-patient examples that show the expected table layout.

- `pseudo_train_val.csv` matches `config/base_config.yaml`.
- `pseudo_test.csv` matches `config/evaluation_config.yaml`.

`Path` is interpreted relative to `data_dir`. The referenced image files are placeholders and are not included.

Required columns for the default ATSF and DL-baseline configs:

- `ID`, `Path`, `Side`
- `V1HIPF`, `V1HIPI`
- `AGE`, `BMI`
- `DRINK3`, `SMOKE`, `STEVER`, `RA`, `PARENTHIP`, `FRACTURE`

`use` is required for training and validation CSVs and should contain `train` or `val`.

Additional columns such as `V2FND`, `V1HIPW`, and `V1HIPWO` are included because the CoxPH / FRAX-style baseline scripts can use them.
