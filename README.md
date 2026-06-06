# Weather Classification

This project is a single-entry 4-class weather image classification pipeline.

Class mapping:

- `Data/0` -> `cloudy`
- `Data/1` -> `sunny`
- `Data/2` -> `rainy`
- `Data/3` -> `snowy`

The code does not train or predict any extra class.

## Run

```bash
python main.py
```

The pipeline will:

1. Read 4-class training images from `Data/`.
2. Train an `EfficientNet-B0` classifier.
3. Predict samples under `Test_data/`.
4. Write outputs to `result/`.

## Outputs

After running, the main generated files are:

- `result/best_model.pt`
- `result/train_history.csv`
- `result/predictions.csv`
- `result/predictions_detail.csv`
- `result/submit.csv`
- `result/submit.txt`

`submit.csv` and `submit.txt` use the same 4-class numeric mapping as the dataset:

- `0` -> `cloudy`
- `1` -> `sunny`
- `2` -> `rainy`
- `3` -> `snowy`

## Matrix Test Compatibility

If `Test_data` contains no regular images but has:

- `Test_data/Matrices/Matricestrain_data.npy`

the program switches to matrix compatibility mode automatically.

If this file also exists:

- `Test_data/Matrices/Matricestrain_label.npy`

the program prints a local Macro-F1 for labels that match the configured 4 classes. Labels outside `0..3` are reported as unknown and skipped instead of being treated as an extra weather class.
