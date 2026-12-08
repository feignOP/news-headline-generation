# T3_copy_effect

Pointer minus no pointer, test, best_bertscore.

| Encoder | Δ BLEU D2 | Δ chrF D2 | Δ BERTScore D2 | Δ rare recall D2 | Δ OOV recall D2 | Δ BLEU D2u | Δ chrF D2u | Δ BERTScore D2u | Δ rare recall D2u | Δ OOV recall D2u |
|---|---|---|---|---|---|---|---|---|---|---|
| RNN | 2.85 | 16.27 | 0.0281 | 38.7 | 37.1 | 2.85 | 16.27 | 0.0281 | 38.7 | 37.1 |
| GRU | 5.2 | 13.93 | 0.0203 | 45.3 | 45.4 | 5.2 | 13.93 | 0.0203 | 45.3 | 45.4 |
| LSTM | 6.51 | 15.27 | 0.0223 | 46.7 | 45.9 | 6.51 | 15.27 | 0.0223 | 46.7 | 45.9 |
| BiLSTM | 6.34 | 15.17 | 0.0229 | 48.4 | 45.9 | 6.34 | 15.17 | 0.0229 | 48.4 | 45.9 |
| RNN (Ihina's recipe) | 8.54 | 16.59 | 0.0332 | 46.5 | 44.1 | 8.54 | 16.59 | 0.0332 | 46.5 | 44.1 |
