# T1_architecture_no_pointer

Test, best_bertscore checkpoint. Score columns twice: D2 and D2u. Last row: the original A4 run (BiLSTM_pointer/results/final_test/small_test_runs.csv, FastText best + fix s42), reproduction reference.

| ID | Model | Encoder | Trainable params | Epoch | s/epoch | Val BERTScore D2 | BLEU D2 | chrF D2 | BERTScore P D2 | R D2 | F1 D2 | Val BERTScore D2u | BLEU D2u | chrF D2u | BERTScore P D2u | R D2u | F1 D2u | Unique % | Top-1 % | Adj. repeat % | Len ratio | Rare recall | OOV recall | UNK % (D2) | UNK replaced (D2u) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | RNN 512 | rnn | 6837753.0 | 14.0 | 11.8 | 0.8464 | 0.57 | 12.86 | 0.8503 | 0.8415 | 0.8457 | 0.8464 | 0.57 | 12.86 | 0.8503 | 0.8415 | 0.8457 | 68.9 | 7.4 | 0.0 | 0.933 | 0.0 | 0.0 | 0.0 | 0.0 |
| A2 | GRU 512 | gru | 7671289.0 | 14.0 | 13.0 | 0.8708 | 2.54 | 20.39 | 0.877 | 0.8628 | 0.8697 | 0.8708 | 2.54 | 20.39 | 0.877 | 0.8628 | 0.8697 | 99.9 | 0.2 | 0.0 | 0.874 | 0.9 | 0.0 | 0.0 | 0.0 |
| A3 | LSTM 512 | lstm | 8088057.0 | 14.0 | 12.3 | 0.8726 | 2.93 | 21.4 | 0.8795 | 0.8662 | 0.8726 | 0.8726 | 2.93 | 21.4 | 0.8795 | 0.8662 | 0.8726 | 100.0 | 0.1 | 0.0 | 0.878 | 1.0 | 0.0 | 0.0 | 0.0 |
| A4 | BiLSTM 256x2 | bilstm | 7563769.0 | 21.0 | 14.0 | 0.8745 | 3.48 | 22.47 | 0.879 | 0.8667 | 0.8726 | 0.8745 | 3.48 | 22.47 | 0.879 | 0.8667 | 0.8726 | 100.0 | 0.1 | 0.0 | 0.911 | 1.3 | 0.0 | 0.0 | 0.0 |
| A4 orig | original run (grey) |  |  |  |  |  | 2.85 | 22.27 |  |  | 0.8732 |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
