# T6_ihina_rnn

Test, best_bertscore, D2 and D2u; R0 own and the Colab reference in the D2 columns. I1/I2: her new notebook (comparison/rnn_v2), with her own decoding and her reported numbers in the D2 columns.

| ID | Model | Encoder | Trainable params | Epoch | s/epoch | Val BERTScore D2 | BLEU D2 | chrF D2 | BERTScore P D2 | R D2 | F1 D2 | Val BERTScore D2u | BLEU D2u | chrF D2u | BERTScore P D2u | R D2u | F1 D2u | Unique % | Top-1 % | Adj. repeat % | Len ratio | Rare recall | OOV recall | UNK % (D2) | UNK replaced (D2u) | % copied | mean p_gen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| R0 | M4 scaled dot x1 (as built) | rnn | 4362745.0 | 30.0 | 5.0 | 0.8357 | 0.16 | 11.97 | 0.8357 | 0.835 | 0.8352 | 0.8357 | 0.16 | 11.97 | 0.8357 | 0.835 | 0.8352 | 25.7 | 7.2 | 0.0 | 0.969 | 0.2 | 0.0 | 0.0 | 0.0 |  |  |
| R1 | M4 scaled dot x13 | rnn | 4362745.0 | 26.0 | 4.9 | 0.8343 | 0.42 | 13.4 | 0.8358 | 0.8321 | 0.8338 | 0.8343 | 0.42 | 13.4 | 0.8358 | 0.8321 | 0.8338 | 68.7 | 15.6 | 0.0 | 0.816 | 0.3 | 0.0 | 0.0 | 0.0 |  |  |
| R2 | M4 Bahdanau x1 | rnn | 4494329.0 | 26.0 | 3.5 | 0.8297 | 0.24 | 11.5 | 0.8285 | 0.8313 | 0.8297 | 0.8297 | 0.24 | 11.5 | 0.8285 | 0.8313 | 0.8297 | 27.1 | 6.0 | 0.0 | 0.86 | 0.0 | 0.0 | 0.0 | 0.0 |  |  |
| R3 | M4 Bahdanau x13 | rnn | 4494329.0 | 30.0 | 5.5 | 0.849 | 0.65 | 14.3 | 0.8498 | 0.846 | 0.8477 | 0.849 | 0.65 | 14.3 | 0.8498 | 0.846 | 0.8477 | 94.5 | 1.7 | 0.0 | 0.861 | 0.2 | 0.0 | 0.0 | 0.0 |  |  |
| R0 own | R0 best (val loss), her decoding (beam 4, lp 0.6 GNMT) |  |  |  |  |  | 0.07 | 7.95 |  |  | 0.7988 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| ref | Ihina's Colab M4 numbers (beam 4) |  |  |  |  |  | 0.11 | 9.94 |  |  | 0.8253 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| I1 | Ihina RNN 512 (her recipe) | rnn | 9365753.0 | 30.0 | 8.2 | 0.8676 | 3.23 | 20.63 | 0.8693 | 0.8624 | 0.8657 | 0.8676 | 3.23 | 20.63 | 0.8693 | 0.8624 | 0.8657 | 99.9 | 0.2 | 0.0 | 0.912 | 1.5 | 0.0 | 0.0 | 0.0 |  |  |
| I2 | Ihina RNN 512 + pointer (her recipe) | rnn | 9367078.0 | 12.0 | 8.4 | 0.8975 | 11.77 | 37.22 | 0.9034 | 0.8947 | 0.8989 | 0.8975 | 11.77 | 37.22 | 0.9034 | 0.8947 | 0.8989 | 100.0 | 0.1 | 0.0 | 0.877 | 48.0 | 44.1 | 0.0 | 0.0 | 78.0 | 0.3678 |
| I1 own | I1 best val chrF (her rule), her beam (size chosen on val, lp 1, min len 3, no blocking) |  |  |  |  |  | 3.15 | 20.62 |  |  | 0.8643 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| I1 ref | Ihina's own numbers (her notebook, beam 8) |  |  |  |  |  | 3.41 | 20.38 |  |  | 0.8631 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| I2 own | I2 best val chrF (her rule), her beam (size chosen on val, lp 1, min len 3, no blocking) |  |  |  |  |  | 11.71 | 36.98 |  |  | 0.895 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| I2 ref | Ihina's own numbers (her notebook, beam 8) |  |  |  |  |  | 11.39 | 36.78 |  |  | 0.8961 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
