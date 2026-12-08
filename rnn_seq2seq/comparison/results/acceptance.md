# Acceptance checks after the GPU runs

- [x] G0 best + own decoding: test chrF 35.39 vs 35.43 (Tikul Colab), tolerance 1.5 -> PASS
- [ ] R0 best + own decoding: test chrF 7.95 vs 9.94 (Ihina Colab), tolerance 1.5 -> FAIL
- [x] I1 best_chrf + her own decoding: test chrF 20.62 vs 20.38 (Ihina's notebook), tolerance 1.5 -> PASS
- [x] I2 best_chrf + her own decoding: test chrF 36.98 vs 36.78 (Ihina's notebook), tolerance 1.5 -> PASS
- [x] A3 best_bertscore greedy val BERTScore 0.8665 vs original 0.8665 (BiLSTM/sweeps/H_enc/lstm_final_s42/result.json), tolerance 0.003 -> PASS
- [x] A4 best_bertscore greedy val BERTScore 0.8668 vs original 0.867 (BiLSTM/sweeps/E2/E_enc1_dec2_resTrue_lr0.003_outluong_tanh_s42/result.json), tolerance 0.003 -> PASS

ALL: FAIL
