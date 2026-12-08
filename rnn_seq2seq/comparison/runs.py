"""Run table shared by analyze.py and decode_all.py (stdlib only, so the TF env can import it)."""

# ID -> (block, run folder from rnn_seq2seq/, label, encoder, pointer/copy)
RUNS = {
    "A1": ("A", "comparison/arch/runs/A1_rnn512", "RNN 512", "rnn", False),
    "A2": ("A", "comparison/arch/runs/A2_gru512", "GRU 512", "gru", False),
    "A3": ("A", "comparison/arch/runs/A3_lstm512", "LSTM 512", "lstm", False),
    "A4": ("A", "comparison/arch/runs/A4_bilstm256x2", "BiLSTM 256x2", "bilstm", False),
    "A5": ("A", "comparison/arch/runs/A5_rnn512_ptr", "RNN 512 + pointer", "rnn", True),
    "A6": ("A", "comparison/arch/runs/A6_gru512_ptr", "GRU 512 + pointer", "gru", True),
    "A7": ("A", "comparison/arch/runs/A7_lstm512_ptr", "LSTM 512 + pointer", "lstm", True),
    "A8": ("A", "BiLSTM_pointer/runs/ptr_s42", "BiLSTM 256x2 + pointer", "bilstm", True),
    "G0": ("B", "comparison/gru/runs/G0_gru256_copy_ft831", "GRU 256 pointer x8.31 (as built)", "gru", True),
    "G1": ("B", "comparison/gru/runs/G1_gru256_copy", "GRU 256 pointer x13", "gru", True),
    "G2": ("B", "comparison/gru/runs/G2_gru256_nocopy", "GRU 256 no pointer x13", "gru", False),
    "G3": ("B", "comparison/gru/runs/G3_gru512_copy", "GRU 512 pointer x13", "gru", True),
    "G4": ("B", "comparison/gru/runs/G4_gru512_nocopy", "GRU 512 no pointer x13", "gru", False),
    "R0": ("C", "comparison/rnn/runs/R0_m4", "M4 scaled dot x1 (as built)", "rnn", False),
    "R1": ("C", "comparison/rnn/runs/R1_m4_x13", "M4 scaled dot x13", "rnn", False),
    "R2": ("C", "comparison/rnn/runs/R2_m4_bahdanau", "M4 Bahdanau x1", "rnn", False),
    "R3": ("C", "comparison/rnn/runs/R3_m4_x13_bahdanau", "M4 Bahdanau x13", "rnn", False),
    "I1": ("D", "comparison/rnn_v2/runs/I1", "Ihina RNN 512 (her recipe)", "rnn", False),
    "I2": ("D", "comparison/rnn_v2/runs/I2", "Ihina RNN 512 + pointer (her recipe)", "rnn", True),
}
