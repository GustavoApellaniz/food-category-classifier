### group_1

| Model | Inputs | Runs | Val macro-F1 | Test macro-F1 | Test accuracy | Train time (s) |
|---|---|---|---|---|---|---|
| Majority class | both | 1 | 0.034 | 0.034 | 0.206 | 0 |
| HistGradientBoosting | nutrients | 3 | 0.701 ± 0.003 | 0.706 ± 0.003 | 0.778 | 7 |
| LogisticRegression | nutrients | 1 | 0.570 | 0.573 | 0.641 | 5 |
| TF-IDF + LogisticRegression | text | 1 | 0.830 | 0.834 | 0.875 | 349 |
| TF-IDF + LogisticRegression | both | 1 | 0.834 | 0.836 | 0.877 | 386 |
| PyTorch fusion (ours) | nutrients | 3 | 0.674 ± 0.008 | 0.670 ± 0.008 | 0.749 | 9 |
| PyTorch fusion (ours) | text | 3 | 0.833 ± 0.001 | 0.825 ± 0.001 | 0.877 | 626 |
| PyTorch fusion (ours) | both | 3 | 0.851 ± 0.000 | 0.842 ± 0.001 | 0.890 | 489 |

### group_2

| Model | Inputs | Runs | Val macro-F1 | Test macro-F1 | Test accuracy | Train time (s) |
|---|---|---|---|---|---|---|
| Majority class | both | 1 | 0.004 | 0.004 | 0.090 | 0 |
| HistGradientBoosting | nutrients | 3 | 0.523 ± 0.000 | 0.533 ± 0.002 | 0.626 | 13 |
| LogisticRegression | nutrients | 1 | 0.343 | 0.348 | 0.414 | 26 |
| TF-IDF + LogisticRegression | text | 1 | 0.731 | 0.735 | 0.812 | 685 |
| TF-IDF + LogisticRegression | both | 1 | 0.738 | 0.737 | 0.815 | 1139 |
| PyTorch fusion (ours) | nutrients | 3 | 0.458 ± 0.008 | 0.465 ± 0.007 | 0.551 | 18 |
| PyTorch fusion (ours) | text | 3 | 0.731 ± 0.005 | 0.730 ± 0.002 | 0.817 | 779 |
| PyTorch fusion (ours) | both | 3 | 0.752 ± 0.001 | 0.746 ± 0.001 | 0.835 | 771 |
