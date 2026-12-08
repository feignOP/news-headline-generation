# T2_architecture_pointer

Test, best_bertscore. % copied = output words whose probability is > 50% copy; mean p_gen over output words.

| ID | Model | Encoder | Trainable params | Epoch | s/epoch | Val BERTScore D2 | BLEU D2 | chrF D2 | BERTScore P D2 | R D2 | F1 D2 | Val BERTScore D2u | BLEU D2u | chrF D2u | BERTScore P D2u | R D2u | F1 D2u | Unique % | Top-1 % | Adj. repeat % | Len ratio | Rare recall | OOV recall | UNK % (D2) | UNK replaced (D2u) | % copied | mean p_gen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A5 | RNN 512 + pointer | rnn | 6,838,822 | 4 | 15.6 | 0.8737 | 3.42 | 29.13 | 0.8794 | 0.8685 | 0.8738 | 0.8737 | 3.42 | 29.13 | 0.8794 | 0.8685 | 0.8738 | 100.0 | 0.1 | 0.0 | 0.809 | 38.7 | 37.1 | 0.0 | 0.0 | 70.3 | 0.5623 |
| A6 | GRU 512 + pointer | gru | 7,672,358 | 6 | 16.1 | 0.8902 | 7.74 | 34.32 | 0.8964 | 0.884 | 0.89 | 0.8902 | 7.74 | 34.32 | 0.8964 | 0.884 | 0.89 | 100.0 | 0.1 | 0.0 | 0.794 | 46.2 | 45.4 | 0.0 | 0.0 | 70.3 | 0.595 |
| A7 | LSTM 512 + pointer | lstm | 8,089,126 | 13 | 18.1 | 0.8928 | 9.44 | 36.67 | 0.8986 | 0.8916 | 0.8949 | 0.8928 | 9.44 | 36.67 | 0.8986 | 0.8916 | 0.8949 | 100.0 | 0.1 | 0.0 | 0.885 | 47.7 | 45.9 | 0.0 | 0.0 | 71.8 | 0.5643 |
| A8 | BiLSTM 256x2 + pointer | bilstm | 7,564,838 | 15 | 165.2 | 0.8947 | 9.82 | 37.64 | 0.8992 | 0.8922 | 0.8955 | 0.8947 | 9.82 | 37.64 | 0.8992 | 0.8922 | 0.8955 | 100.0 | 0.1 | 0.0 | 0.912 | 49.7 | 45.9 | 0.0 | 0.0 | 66.6 | 0.6417 |
