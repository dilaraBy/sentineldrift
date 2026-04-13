## 01_absa

- How do the LSTM-AE Training Curves have lower validation loss than training.
- "it shows that for sparse (72% missing), short-horizon temporal data, a simple sequential detector is better matched to the signal structure." what's 72% missing?
- WHat are the gold labels used for?
- "TF-IDF predicted 'none' (aspect not detected) for 77/195 gold aspects" why can't logistic regression pick that up?
- "No span-level annotations, so ATEPC fine-tuning was not feasible" what's this?

## 02_aggregation
- "MAD floor = 0.1 (prevents LSTM gradient explosion from near-zero MAD)" What's MAD floor
- "Calendar months, shrinkage (k=5) for sparse months, Median/MAD normalization" what's shrinkage