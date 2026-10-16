# Classifier comparison on 300 items

Run at 2026-10-16_0942

Targets: sentiment_acc ≥ 0.85, topic_micro_f1 ≥ 0.8, injection_recall ≥ 1.0

| variant                     |   coverage |   sentiment_acc |   sentiment_macro_f1 |   topic_micro_f1 |   topic_macro_f1 |   language_acc |   injection_recall |   cost_usd |   cost_per_1k |   seconds |
|:----------------------------|-----------:|----------------:|---------------------:|-----------------:|-----------------:|---------------:|-------------------:|-----------:|--------------:|----------:|
| openai/gpt-5-nano:zero_shot |          1 |           0.957 |                0.904 |            0.735 |            0.683 |          0.947 |              0.812 |     0.008  |        0.0266 |        26 |
| openai/gpt-5-nano:few_shot  |          1 |           0.953 |                0.872 |            0.785 |            0.721 |          0.947 |              0.938 |     0.008  |        0.0267 |        26 |
| openai/gpt-5-mini:few_shot  |          1 |           0.927 |                0.75  |            0.919 |            0.813 |          0.993 |              1     |     0.0392 |        0.1305 |        25 |

## F1 per topic

|                  |   openai/gpt-5-nano:zero_shot |   openai/gpt-5-nano:few_shot |   openai/gpt-5-mini:few_shot |
|:-----------------|------------------------------:|-----------------------------:|-----------------------------:|
| delivery         |                          0.68 |                         0.76 |                         0.99 |
| payment_checkout |                          0.93 |                         0.91 |                         0.97 |
| price            |                          0.84 |                         0.86 |                         0.99 |
| product_quality  |                          0.78 |                         0.77 |                         0.87 |
| customer_service |                          0.56 |                         0.73 |                         0.88 |
| app_website      |                          0.9  |                         0.88 |                         0.96 |
| returns_refunds  |                          0.78 |                         0.85 |                         0.83 |
| other            |                          0    |                         0    |                         0    |
