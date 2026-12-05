# Bot Bidder Detection

Detects bot bidders on an online auction platform using deep learning, built on the Kaggle competition [Facebook Recruiting IV: Human or Robot?](https://www.kaggle.com/c/facebook-recruiting-iv-human-or-bot). It compares a BiLSTM on raw bid sequences, a residual MLP on engineered behavioural features, and ensembles of both.

Deep Learning group project.

**Tech stack:** Python, PyTorch, scikit-learn, pandas, NumPy, Matplotlib, Seaborn

## Approach
- **BiLSTM with attention pooling:** a 2-layer bidirectional LSTM over each bidder's time-ordered bids, with learned embeddings for device, country and merchandise.
- **Residual MLP:** 44 bidder-level features (bid counts, timing, Shannon entropy, IP/device concentration, interaction terms, and an activity flag).
- **Ensembles:** a weighted linear blend and a rank-average blend.
- **Model selection:** ranked by MCC (then F1 and PR-AUC) because the classes are heavily imbalanced. Uses best-epoch checkpoints and a ReduceLROnPlateau scheduler.

## Results (validation)
| Model | AUC-ROC | PR-AUC | MCC | F1 |
|---|---|---|---|---|
| BiLSTM | 0.896 | 0.308 | 0.371 | 0.400 |
| **MLP (selected)** | 0.936 | 0.574 | **0.633** | 0.650 |
| Ensemble (linear) | 0.937 | **0.642** | 0.632 | 0.651 |
| Ensemble (rank) | **0.937** | 0.615 | 0.632 | 0.651 |

There are two operating points:
- **Balanced (threshold 0.81):** precision 0.68.
- **High-recall (threshold 0.44):** catches 90% of bots.

## Run
Download `bids.csv`, `train.csv` and `test.csv` from the Kaggle competition into the same folder, then run `bot_bidder_detection.ipynb` (GPU recommended).
