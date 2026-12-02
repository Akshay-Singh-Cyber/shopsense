# Recommender evaluation

Leave-last-out on 20,000 test users, full-catalogue ranking over 25,612 products, seen items excluded.

|            |   recall@10 |   ndcg@10 |   mrr@10 |   coverage |   novelty |   ndcg_lift_vs_popularity |   seconds |
|:-----------|------------:|----------:|---------:|-----------:|----------:|--------------------------:|----------:|
| hybrid     |      0.0683 |    0.0382 |   0.0291 |     0.7096 |    9.6459 |                     190.9 |     75.1  |
| item_knn   |      0.0566 |    0.0321 |   0.0247 |     0.8333 |   11.6284 |                     145   |      5.83 |
| pure_svd   |      0.0384 |    0.0211 |   0.0159 |     0.0187 |    7.5725 |                      61   |      6.83 |
| popularity |      0.0259 |    0.0131 |   0.0093 |     0.0007 |    5.8014 |                       0   |      5.46 |
| content    |      0.0244 |    0.0119 |   0.0082 |     0.7147 |   12.2145 |                      -8.9 |     55.81 |

Hybrid weights (tuned on validation): `{'item_knn': 0.5, 'pure_svd': 0.5, 'content': 0.25, 'popularity': 0.1}`

## Recall@10 by user history length (cold vs heavy users)

|            |    <=4 |    5-9 |   10-19 |    20+ |
|:-----------|-------:|-------:|--------:|-------:|
| popularity | 0.0298 | 0.0247 |  0.0246 | 0.0142 |
| item_knn   | 0.064  | 0.0577 |  0.0438 | 0.0296 |
| pure_svd   | 0.0425 | 0.0396 |  0.0282 | 0.0272 |
| content    | 0.0262 | 0.0254 |  0.0174 | 0.0201 |
| hybrid     | 0.0799 | 0.0683 |  0.0503 | 0.039  |

![results](recsys_results.png)