# T4_checkpoint_rule

D2. best = lowest val loss, best_bertscore = highest greedy val BERTScore (the reported model).

Block A ranking by test BERTScore: best ['A8', 'A7', 'A6', 'A4', 'A3', 'A5', 'A2', 'A1'] | best_bertscore ['A8', 'A7', 'A6', 'A5', 'A3', 'A4', 'A2', 'A1'] | CHANGES

Block B ranking by test BERTScore: best ['G1', 'G3', 'G0', 'G4', 'G2'] | best_bertscore ['G1', 'G3', 'G0', 'G4', 'G2'] | same

Block C ranking by test BERTScore: best ['R3', 'R1', 'R2', 'R0'] | best_bertscore ['R3', 'R0', 'R1', 'R2'] | CHANGES

Block D ranking by test BERTScore: best ['I2', 'I1'] | best_bertscore ['I2', 'I1'] | same

| ID | Model | epoch best | val BERTScore best | test chrF best | test BERTScore best | epoch best_bertscore | val BERTScore best_bertscore | test chrF best_bertscore | test BERTScore best_bertscore |
|---|---|---|---|---|---|---|---|---|---|
| A1 | RNN 512 | 15 | 0.8443 | 13.4 | 0.8459 | 14 | 0.8464 | 12.86 | 0.8457 |
| A2 | GRU 512 | 15 | 0.8707 | 21.0 | 0.8695 | 14 | 0.8708 | 20.39 | 0.8697 |
| A3 | LSTM 512 | 16 | 0.8731 | 21.94 | 0.8724 | 14 | 0.8726 | 21.4 | 0.8726 |
| A4 | BiLSTM 256x2 | 21 | 0.8745 | 22.47 | 0.8726 | 21 | 0.8745 | 22.47 | 0.8726 |
| A5 | RNN 512 + pointer | 6 | 0.8695 | 27.75 | 0.8712 | 4 | 0.8737 | 29.13 | 0.8738 |
| A6 | GRU 512 + pointer | 8 | 0.8906 | 35.98 | 0.892 | 6 | 0.8902 | 34.32 | 0.89 |
| A7 | LSTM 512 + pointer | 7 | 0.8928 | 35.9 | 0.8923 | 13 | 0.8928 | 36.67 | 0.8949 |
| A8 | BiLSTM 256x2 + pointer | 9 | 0.8967 | 37.51 | 0.8966 | 15 | 0.8947 | 37.64 | 0.8955 |
| G0 | GRU 256 pointer x8.31 (as built) | 10 | 0.872 | 30.36 | 0.8706 | 24 | 0.874 | 31.19 | 0.8723 |
| G1 | GRU 256 pointer x13 | 10 | 0.8719 | 30.32 | 0.8719 | 27 | 0.8729 | 30.97 | 0.8735 |
| G2 | GRU 256 no pointer x13 | 26 | 0.8648 | 19.03 | 0.8643 | 29 | 0.8651 | 19.0 | 0.8643 |
| G3 | GRU 512 pointer x13 | 7 | 0.8728 | 30.61 | 0.8717 | 23 | 0.8732 | 30.65 | 0.8732 |
| G4 | GRU 512 no pointer x13 | 11 | 0.8658 | 19.0 | 0.8653 | 23 | 0.8667 | 19.73 | 0.8668 |
| R0 | M4 scaled dot x1 (as built) | 5 | 0.8189 | 9.94 | 0.8189 | 30 | 0.8357 | 11.97 | 0.8352 |
| R1 | M4 scaled dot x13 | 8 | 0.8314 | 11.68 | 0.8309 | 26 | 0.8343 | 13.4 | 0.8338 |
| R2 | M4 Bahdanau x1 | 7 | 0.8206 | 8.28 | 0.8209 | 26 | 0.8297 | 11.5 | 0.8297 |
| R3 | M4 Bahdanau x13 | 12 | 0.8414 | 12.45 | 0.8417 | 30 | 0.849 | 14.3 | 0.8477 |
| I1 | Ihina RNN 512 (her recipe) | 8 | 0.8545 | 15.71 | 0.854 | 30 | 0.8676 | 20.63 | 0.8657 |
| I2 | Ihina RNN 512 + pointer (her recipe) | 8 | 0.8961 | 36.65 | 0.8967 | 12 | 0.8975 | 37.22 | 0.8989 |
