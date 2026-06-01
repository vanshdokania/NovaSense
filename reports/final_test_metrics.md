# Final test evaluation (single run)

**Policy:** Champion chosen on **validation only** using **MCC** (tie-break: macro F1).  
**Champion model:** `lightgbm`  
**Test set:** 20% hold-out, stratified, seed 42 — evaluated **once** for the champion.

Early stopping for `lightgbm` stopped at iteration **116** (validation).

## Test metrics

| Metric | Value |
|--------|-------|
| MCC | 0.7946 |
| F1 (macro) | 0.7778 |
| F1 (weighted) | 0.9039 |

Figure: `figures/week3/confusion_matrix_test.png`

## Per-class report

```
precision    recall  f1-score   support

           1       0.82      0.83      0.82        59
           2       0.50      0.56      0.53         9
           3       0.76      0.88      0.82        83
           4       0.97      0.93      0.95       368

    accuracy                           0.90       519
   macro avg       0.76      0.80      0.78       519
weighted avg       0.91      0.90      0.90       519
```

## Notes

- Do not re-tune on test; if models change, treat a new test run as exploratory.
- Main errors are usually between NOVA 3 and 4 (similar nutrient profiles).
