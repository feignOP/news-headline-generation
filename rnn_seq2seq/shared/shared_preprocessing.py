"""
Shared Preprocessing for News Headline Generation
================================================

Common preprocessing for:
    1. Vanilla RNN Encoder-Decoder with Attention
    2. GRU/BiGRU Encoder-Decoder with Attention
    3. LSTM/BiLSTM Encoder-Decoder with Attention

Dataset:
    Inshorts News Dataset

Input:
    content_clean

Target:
    headline_clean

This script:
    1. Loads the shared train, validation, and test datasets.
    2. Builds vocabularies from training data only.
    3. Saves and loads shared vocabulary mappings.
    4. Loads pretrained GloVe 100-dimensional embeddings.
    5. Initializes embedding matrices with OOV handling.
    6. Calculates vocabulary OOV and GloVe coverage.
    7. Encodes news articles and headlines into token IDs.
    8. Provides a shared PyTorch Dataset and batch padding.

All three models should use the same vocabularies,
embedding initialization rules, and sequence preprocessing.
"""

import json
import re
from pathlib import Path
from collections import Counter

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence


# ============================================================
# 1. CONFIGURATION
# ============================================================

# Include all words appearing at least once in training data.
MIN_FREQ = 1

# Special tokens used by all sequence-to-sequence models.
PAD_TOKEN = "<PAD>"  # Padding for shorter sequences
UNK_TOKEN = "<UNK>"  # Words missing from the vocabulary
SOS_TOKEN = "<SOS>"  # Beginning of a headline
EOS_TOKEN = "<EOS>"  # End of a sequence

# Token IDs are fixed across all models.
SPECIAL_TOKENS = [
    PAD_TOKEN,  # Index 0
    UNK_TOKEN,  # Index 1
    SOS_TOKEN,  # Index 2
    EOS_TOKEN   # Index 3
]

# Project directories
_SUFFIX = "_big" if __import__("os").environ.get("FT_DATASET") == "big" else ""   # 86k split: FT_DATASET=big
DATA_DIR = Path("data" + _SUFFIX)
VOCAB_DIR = Path("vocab" + _SUFFIX)
EMBEDDING_PATH = Path("embeddings/glove_100d.word2vec")

# Split possessives and contractions the way GloVe's tokenizer did
# ("india's" -> "india 's", "don't" -> "do n't") so these words get
# their pretrained GloVe vectors instead of random ones.
GLOVE_STYLE_SPLIT = False  # FastText setup: *_clean is already Moses-tokenized (prepare_data.tokenize_fasttext)


# ============================================================
# 2. LOAD DATASETS
# ============================================================

def split_clitics(text):
    """
    Split clitics (case-insensitive, case kept).

        India's   -> India 's        DON'T   -> DO N'T
        india's   -> india 's        don't   -> do n't
        can't     -> ca n't          won't   -> wo n't
        i'm       -> i 'm            they've -> they 've

    Negation is kept as its own token ("n't").
    Abbreviations like k'taka, int'l, b'desh are left alone.
    Running it twice gives the same result.
    """
    text = re.sub(r"(\w)(n't)\b", r"\1 \2", text, flags=re.IGNORECASE)
    text = re.sub(r"(\w)'(s|m|re|ve|ll|d)\b", r"\1 '\2", text, flags=re.IGNORECASE)
    return text


glove_tokenize = split_clitics


def detokenize(text):
    """
    Join split clitics back for display: "india 's" -> "india's".
    Use only for showing headlines; score on the split form.
    """
    text = re.sub(r" (n't|'s|'m|'re|'ve|'ll|'d)\b", r"\1", text, flags=re.IGNORECASE)
    return text

def load_datasets():
    """
    Load the common training, validation, and testing datasets.

    The datasets have already been cleaned and split into:
        Training:   8000 samples
        Validation: 1000 samples
        Testing:    1000 samples

    If GLOVE_STYLE_SPLIT is True, possessives and contractions
    are split with glove_tokenize(); nothing else is changed.
    """

    train_df = pd.read_csv(DATA_DIR / "train.csv")
    val_df = pd.read_csv(DATA_DIR / "val.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")

    if GLOVE_STYLE_SPLIT:
        for df in (train_df, val_df, test_df):
            for col in ("content_clean", "headline_clean"):
                df[col] = df[col].map(glove_tokenize)

    print("\n===== DATASET INFORMATION =====")
    print("Training:", train_df.shape)
    print("Validation:", val_df.shape)
    print("Testing:", test_df.shape)

    return train_df, val_df, test_df


# ============================================================
# 3. BUILD VOCABULARY
# ============================================================

def build_vocab(texts, min_freq=MIN_FREQ):
    """
    Build a word-to-index dictionary.

    Parameters
    ----------
    texts : iterable
        Collection of cleaned text strings.

    min_freq : int
        Minimum frequency required to include a word.

    Returns
    -------
    word2idx : dict
        Dictionary mapping each word to a unique integer.

    Notes
    -----
    - Uses whitespace-based tokenization.
    - Vocabulary is built using training data only.
    - Special tokens occupy indices 0, 1, 2, and 3.
    - Words not in the vocabulary are mapped to UNK
      when encoding text.
    """

    word_counts = Counter()

    # Count word occurrences across all training examples.
    for text in texts:
        tokens = text.split()
        word_counts.update(tokens)

    # Initialize vocabulary with special tokens.
    word2idx = {
        token: idx
        for idx, token in enumerate(SPECIAL_TOKENS)
    }

    # Add words satisfying the minimum frequency.
    for word, count in word_counts.items():

        if count >= min_freq and word not in word2idx:
            word2idx[word] = len(word2idx)

    return word2idx


# ============================================================
# 4. SAVE AND LOAD VOCABULARIES
# ============================================================

def save_vocab(vocab, filename):
    """
    Save a word-to-index dictionary as a JSON file.

    Existing vocabulary files are not overwritten.
    This prevents accidental changes to token IDs
    after models have started training.
    """

    VOCAB_DIR.mkdir(parents=True, exist_ok=True)

    filepath = VOCAB_DIR / filename

    if filepath.exists():
        print(f"Already exists, keeping: {filepath}")
        return

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(
            vocab,
            f,
            ensure_ascii=False,
            indent=2
        )

    print(f"Saved: {filepath}")


def load_vocab(filename):
    """
    Load an existing vocabulary from a JSON file.
    """

    filepath = VOCAB_DIR / filename

    with open(filepath, "r", encoding="utf-8") as f:
        vocab = json.load(f)

    return vocab


# ============================================================
# 5. LOAD PRETRAINED GLOVE
# ============================================================

def load_glove():
    """
    Load pretrained GloVe Wiki + Gigaword embeddings.

    Model:
        glove-wiki-gigaword-100

    Embedding dimension:
        100

    The embeddings must first be downloaded using:
        python download_glove.py
    """

    print("\n===== LOADING GLOVE =====")

    from gensim.models import KeyedVectors   # only the old GloVe path needs gensim

    glove = KeyedVectors.load_word2vec_format(
        str(EMBEDDING_PATH),
        binary=False
    )

    print("GloVe loaded successfully.")
    print("Embedding dimension:", glove.vector_size)
    print("GloVe vocabulary size:", len(glove))

    return glove


# ============================================================
# SHARED GLOVE EMBEDDING INITIALIZATION
# ============================================================

def create_embedding_matrix(
    word2idx,
    glove,
    embedding_dim=100,
    seed=42
):
    """
    Create a pretrained embedding matrix for a vocabulary.

    Parameters
    ----------
    word2idx : dict
        Shared word-to-index vocabulary.

    glove : gensim.models.KeyedVectors
        Pretrained GloVe word embeddings.

    embedding_dim : int
        Dimension of each word embedding (default: 100).

    seed : int
        Random seed for reproducible initialization.

    Returns
    -------
    matrix : numpy.ndarray
        Embedding matrix with shape:
        (vocabulary_size, embedding_dim)

    coverage : float
        Percentage of vocabulary words found in GloVe.

    Initialization rules
    --------------------
    1. Words found in GloVe:
       Use their pretrained 100-dimensional vectors.

    2. Words missing from GloVe:
       Initialize from Normal(0, 0.1).

    3. PAD token:
       Initialize with zeros.

    4. UNK, SOS, and EOS:
       Initialize randomly.

    Notes
    -----
    Embeddings can be fine-tuned or frozen by each model.
    """

    if glove.vector_size != embedding_dim:
        raise ValueError(
            "GloVe dimensions do not match embedding_dim."
        )

    # Use a local random generator for reproducibility.
    rng = np.random.default_rng(seed)

    # Initialize all embeddings randomly.
    matrix = rng.normal(
        loc=0.0,
        scale=0.1,
        size=(len(word2idx), embedding_dim)
    ).astype(np.float32)

    # Padding token must have a zero vector.
    matrix[word2idx[PAD_TOKEN]] = 0.0

    found = 0
    total_words = 0

    # Replace random vectors with pretrained GloVe vectors.
    for word, idx in word2idx.items():

        # Skip special tokens.
        if word in SPECIAL_TOKENS:
            continue

        total_words += 1

        if word in glove:
            matrix[idx] = glove[word]
            found += 1

    coverage = (
        100 * found / total_words
        if total_words > 0 else 0.0
    )

    return matrix, coverage


# ============================================================
# SHARED SEQUENCE ENCODING
# ============================================================

def encode_text(text, word2idx, add_sos=False):
    """
    Convert cleaned text into a sequence of integer IDs.

    Parameters
    ----------
    text : str
        Cleaned article or headline.

    word2idx : dict
        Shared source or target vocabulary.

    add_sos : bool
        True for headlines, False for articles.

    Returns
    -------
    token_ids : list[int]
        Encoded sequence ending with EOS.

    Notes
    -----
    - Uses the same whitespace tokenization as build_vocab().
    - Words missing from the vocabulary are mapped to UNK.
    - Headlines begin with SOS.
    - Both articles and headlines end with EOS.
    """

    tokens = text.split()

    # Convert each token into its vocabulary index.
    token_ids = [
        word2idx.get(token, word2idx[UNK_TOKEN])
        for token in tokens
    ]

    # Add start token for headline sequences.
    if add_sos:
        token_ids.insert(0, word2idx[SOS_TOKEN])

    # Add end token to all sequences.
    token_ids.append(word2idx[EOS_TOKEN])

    return token_ids


# ============================================================
# SHARED PYTORCH DATASET AND BATCH PADDING
# ============================================================

class HeadlineDataset(Dataset):
    """
    PyTorch dataset for news headline generation.

    Each example contains:
        Source: news article + EOS
        Target: SOS + headline + EOS

    Uses the shared source and target vocabularies.
    """

    def __init__(self, dataframe, src_vocab, tgt_vocab):

        self.dataframe = dataframe.reset_index(drop=True)
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):

        row = self.dataframe.iloc[idx]

        # Convert news article into token IDs.
        src_ids = encode_text(
            row["content_clean"],
            self.src_vocab,
            add_sos=False
        )

        # Convert headline into token IDs.
        tgt_ids = encode_text(
            row["headline_clean"],
            self.tgt_vocab,
            add_sos=True
        )

        return (
            torch.tensor(src_ids, dtype=torch.long),
            torch.tensor(tgt_ids, dtype=torch.long)
        )


def collate_fn(batch):
    """
    Pad variable-length articles and headlines in a batch.

    Parameters
    ----------
    batch : list
        List of (source_tensor, target_tensor) pairs.

    Returns
    -------
    src_padded : torch.Tensor
        Padded source sequences [batch_size, max_src_len].

    src_lengths : torch.Tensor
        Actual lengths of source sequences, including EOS.

    tgt_padded : torch.Tensor
        Padded target sequences [batch_size, max_tgt_len].

    Notes
    -----
    - PAD has index 0 in both shared vocabularies.
    - Padding is applied only within each batch.
    - Actual source lengths are preserved for RNN packing.
    - Each model can choose its own batch size.
    """

    src_sequences, tgt_sequences = zip(*batch)

    # Actual source lengths before padding.
    src_lengths = torch.tensor(
        [len(seq) for seq in src_sequences],
        dtype=torch.long
    )

    # Pad news articles.
    src_padded = pad_sequence(
        src_sequences,
        batch_first=True,
        padding_value=0
    )

    # Pad headlines.
    tgt_padded = pad_sequence(
        tgt_sequences,
        batch_first=True,
        padding_value=0
    )

    return src_padded, src_lengths, tgt_padded


# ============================================================
# 6. OOV AND GLOVE COVERAGE ANALYSIS
# ============================================================

def analyze_oov(texts, vocab, glove):
    """
    Calculate vocabulary OOV rate and GloVe token coverage.

    Vocabulary OOV:
        Percentage of dataset tokens not present in the
        training vocabulary.

    GloVe coverage:
        Percentage of dataset tokens that are in the
        vocabulary AND have a pretrained GloVe embedding
        (UNK tokens are not counted as covered).

    These are token-level measurements, meaning
    repeated words are counted each time they appear.

    Returns
    -------
    vocab_oov_rate : float
        Percentage of tokens outside the vocabulary.

    glove_coverage : float
        Percentage of tokens found in GloVe.
    """

    total_tokens = 0
    vocab_oov = 0
    glove_covered = 0

    for text in texts:

        tokens = text.split()

        total_tokens += len(tokens)

        for token in tokens:

            # Count tokens missing from training vocabulary.
            if token not in vocab:
                vocab_oov += 1

            # Count in-vocabulary tokens covered by pretrained GloVe.
            if token in vocab and token in glove:
                glove_covered += 1

    # Prevent division by zero for empty datasets.
    if total_tokens == 0:
        return 0.0, 0.0

    vocab_oov_rate = 100 * vocab_oov / total_tokens
    glove_coverage = 100 * glove_covered / total_tokens

    return vocab_oov_rate, glove_coverage


# ============================================================
# 7. ANALYZE ALL DATA SPLITS
# ============================================================

def run_oov_analysis(datasets, src_vocab, tgt_vocab, glove):
    """
    Report OOV rates and GloVe coverage for articles
    and headlines in each dataset split.

    The same vocabularies are used for all splits.
    """

    print("\n===== OOV ANALYSIS =====")

    for dataset_name, df in datasets.items():

        # Source: cleaned news articles
        src_oov, src_glove = analyze_oov(
            df["content_clean"],
            src_vocab,
            glove
        )

        # Target: cleaned headlines
        tgt_oov, tgt_glove = analyze_oov(
            df["headline_clean"],
            tgt_vocab,
            glove
        )

        print(f"\n{dataset_name} Dataset")

        print(f"Article vocabulary OOV: {src_oov:.2f}%")
        print(f"Article GloVe coverage: {src_glove:.2f}%")

        print(f"Headline vocabulary OOV: {tgt_oov:.2f}%")
        print(f"Headline GloVe coverage: {tgt_glove:.2f}%")



# ============================================================
# 8. MAIN EXECUTION
# ============================================================

def main():

    # Step 1: Load the shared datasets
    train_df, val_df, test_df = load_datasets()

    # Step 2: Build vocabularies using training data only
    generated_src_vocab = build_vocab(
        train_df["content_clean"]
    )

    generated_tgt_vocab = build_vocab(
        train_df["headline_clean"]
    )

    # Step 3: Save vocabularies if they do not exist
    save_vocab(generated_src_vocab, "src_vocab.json")
    save_vocab(generated_tgt_vocab, "tgt_vocab.json")

    # Step 4: Load the saved vocabularies
    src_vocab = load_vocab("src_vocab.json")
    tgt_vocab = load_vocab("tgt_vocab.json")

    # Check consistency with the existing shared vocabularies
    if src_vocab != generated_src_vocab:
        raise ValueError(
            "Saved source vocabulary differs from "
            "the current training data or configuration."
        )

    if tgt_vocab != generated_tgt_vocab:
        raise ValueError(
            "Saved target vocabulary differs from "
            "the current training data or configuration."
        )

    print("\n===== VOCABULARY INFORMATION =====")
    print("Source vocabulary size:", len(src_vocab))
    print("Target vocabulary size:", len(tgt_vocab))
    print("Minimum frequency:", MIN_FREQ)

    # Step 5: Load pretrained GloVe embeddings
    glove = load_glove()

    # Step 6: Initialize shared embedding matrices
    print("\n===== SHARED EMBEDDING MATRICES =====")

    src_matrix, src_coverage = create_embedding_matrix(
        src_vocab,
        glove
    )

    tgt_matrix, tgt_coverage = create_embedding_matrix(
        tgt_vocab,
        glove
    )

    print("Source matrix shape:", src_matrix.shape)
    print("Target matrix shape:", tgt_matrix.shape)

    print(f"Source GloVe coverage: {src_coverage:.2f}%")
    print(f"Target GloVe coverage: {tgt_coverage:.2f}%")

    # Verify padding embeddings are zero
    assert np.all(src_matrix[src_vocab[PAD_TOKEN]] == 0)
    assert np.all(tgt_matrix[tgt_vocab[PAD_TOKEN]] == 0)

    print("Padding embeddings verified successfully.")

    # Step 7: Analyze vocabulary OOV and GloVe coverage
    datasets = {
        "Training": train_df,
        "Validation": val_df,
        "Testing": test_df
    }

    run_oov_analysis(
        datasets,
        src_vocab,
        tgt_vocab,
        glove
    )



    
    # Step 8: Verify shared sequence encoding
    print("\n===== SEQUENCE ENCODING TEST =====")

    sample_article = train_df.iloc[0]["content_clean"]
    sample_headline = train_df.iloc[0]["headline_clean"]

    article_ids = encode_text(
        sample_article,
        src_vocab
    )

    headline_ids = encode_text(
        sample_headline,
        tgt_vocab,
        add_sos=True
    )

    print("Article sequence length:", len(article_ids))
    print("Headline sequence length:", len(headline_ids))

    print("Article ends with EOS:",
          article_ids[-1] == src_vocab[EOS_TOKEN])

    print("Headline starts with SOS:",
          headline_ids[0] == tgt_vocab[SOS_TOKEN])

    print("Headline ends with EOS:",
          headline_ids[-1] == tgt_vocab[EOS_TOKEN])

    
    # Step 9: Verify shared batch padding
    print("\n===== BATCH PADDING TEST =====")

    from torch.utils.data import DataLoader

    train_dataset = HeadlineDataset(
        train_df,
        src_vocab,
        tgt_vocab
    )

    sample_loader = DataLoader(
    train_dataset,
    batch_size=4,
    shuffle=False,
    collate_fn=collate_fn
)

    src_batch, src_lengths, tgt_batch = next(iter(sample_loader))

    print("Source batch shape:", src_batch.shape)
    print("Target batch shape:", tgt_batch.shape)
    print("Source lengths:", src_lengths.tolist())

    # Check that all source lengths are valid.
    assert torch.all(src_lengths <= src_batch.size(1))

    # Check that source lengths include EOS.
    for i, length in enumerate(src_lengths):
        assert src_batch[i, length - 1].item() == src_vocab[EOS_TOKEN]

    print("Batch padding verified successfully.")

        # Step 10: Verify unknown-word handling
    print("\n===== UNKNOWN WORD TEST =====")

    unknown_word = "<definitely_not_in_vocabulary_123>"

    encoded = encode_text(
        unknown_word,
        src_vocab
    )

    assert encoded == [
        src_vocab[UNK_TOKEN],
        src_vocab[EOS_TOKEN]
    ]

    print("Unknown words correctly mapped to UNK.")




# Run preprocessing only when this file is executed directly
if __name__ == "__main__":
    main()
