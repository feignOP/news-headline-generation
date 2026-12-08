"""
Ihina's stacked vanilla-RNN headline model (stacked_RNN/Teammate1_Stacked_RNN.ipynb), ported for the
architecture comparison.

Her code is copied from the notebook cells unchanged (cells 13, 26, 28, 32, 34, 37, 63); every change is
marked "COMPARISON". Removed: Colab/Drive/upload/display/plot code and the verification cells.
New switches (defaults = her setting):
    emb_scale       encoder and decoder embedding outputs are multiplied by it (default 1.0)
    attention_type  her "none" | "unscaled" | "scaled", plus "bahdanau":
                    score = v^T tanh(W1 h_i + W2 s), attn_dim = hidden_dim, same query (previous top
                    decoder hidden state) and the same padding mask as her dot-product attention.
Also here (COMPARISON): d2_beam_decode runs her model inside the shared decoder comparison/common/d2.py
(the same beam search, repeat block and <UNK> replacement as every other model).

Run the checks from rnn_seq2seq/:   python comparison/rnn/rnn_model.py
"""

import math
import random
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

REPO_ROOT = Path(__file__).resolve().parents[2]   # rnn_seq2seq/
sys.path.insert(0, str(REPO_ROOT / "shared"))

import shared_preprocessing as sp                 # noqa: E402  (HeadlineDataset, collate_fn, as hers)
from fasttext_embeddings import load_matrix       # noqa: E402

PAD_IDX, UNK_IDX, SOS_IDX, EOS_IDX = 0, 1, 2, 3
# notebook cell 59: ids used by her beam search
EVAL_PAD_ID, EVAL_UNK_ID, EVAL_SOS_ID, EVAL_EOS_ID = PAD_IDX, UNK_IDX, SOS_IDX, EOS_IDX


@lru_cache(maxsize=1)
def load_matrices():
    """COMPARISON: notebook cell 22 globals src_embedding_matrix / tgt_embedding_matrix."""
    return load_matrix("team", "src"), load_matrix("team", "tgt")


# ---- notebook cell 13: set_seed (unchanged unless marked COMPARISON)
def set_seed(seed=42):
    """
    Initialize random seeds across Python, NumPy,
    and PyTorch to improve reproducibility.

    Parameters
    ----------
    seed : int
        Random seed used throughout the experiments.
    """

    # Python random number generator
    random.seed(seed)

    # NumPy random number generator
    np.random.seed(seed)

    # PyTorch CPU random number generator
    torch.manual_seed(seed)

    # PyTorch GPU random number generators
    if torch.cuda.is_available():

        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        # Prefer deterministic cuDNN operations
        torch.backends.cudnn.deterministic = True

        # Disable automatic cuDNN algorithm benchmarking
        torch.backends.cudnn.benchmark = False


# ---- notebook cell 26: RNNEncoder (unchanged unless marked COMPARISON)
class RNNEncoder(nn.Module):
    """
    Vanilla RNN encoder with pretrained FastText embeddings.

    The encoder converts a sequence of source token IDs
    into hidden representations.

    Parameters
    ----------
    embedding_matrix : np.ndarray
        Pretrained source FastText embedding matrix.

    hidden_dim : int
        Dimension of each recurrent hidden state.

    num_layers : int
        Number of stacked encoder RNN layers.

    dropout : float
        Dropout probability.

    freeze_embeddings : bool
        Whether pretrained embeddings remain frozen.

    pad_idx : int
        Index of the padding token.
    """

    def __init__(
        self,
        embedding_matrix,
        hidden_dim=256,
        num_layers=1,
        dropout=0.3,
        freeze_embeddings=True,
        pad_idx=0,
        emb_scale=1.0              # COMPARISON: embedding outputs multiplied by this
    ):

        super().__init__()
        self.emb_scale = emb_scale  # COMPARISON

        # Store encoder configuration
        self.vocab_size = embedding_matrix.shape[0]
        self.embedding_dim = embedding_matrix.shape[1]
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.pad_idx = pad_idx

        # Convert the pretrained NumPy matrix into a tensor
        embedding_weights = torch.tensor(
            embedding_matrix,
            dtype=torch.float32
        )

        # Initialize the embedding layer using FastText
        self.embedding = nn.Embedding.from_pretrained(
            embeddings=embedding_weights,
            freeze=freeze_embeddings,
            padding_idx=pad_idx
        )

        # Dropout applied to input embeddings
        self.embedding_dropout = nn.Dropout(dropout)

        # Vanilla recurrent neural network
        self.rnn = nn.RNN(

            input_size=self.embedding_dim,

            hidden_size=self.hidden_dim,

            num_layers=self.num_layers,

            nonlinearity="tanh",

            # Tensor layout: (batch, sequence, features)
            batch_first=True,

            # Recurrent-layer dropout is applicable only
            # when more than one recurrent layer is used.
            dropout=dropout if num_layers > 1 else 0.0,

            bidirectional=False
        )


    def forward(self, src, src_lengths):
        """
        Forward propagation through the encoder.

        Parameters
        ----------
        src : torch.Tensor
            Source token IDs with shape (B, S).

        src_lengths : torch.Tensor
            Actual source sequence lengths with shape (B,).

        Returns
        -------
        encoder_outputs : torch.Tensor
            Hidden states at all source positions.
            Shape: (B, S, H).

        encoder_hidden : torch.Tensor
            Final hidden state of each encoder layer.
            Shape: (L, B, H).

        B = batch size
        S = source sequence length
        H = hidden dimension
        L = number of recurrent layers
        """

        # Convert token IDs into pretrained embeddings
        # Shape: (B, S) -> (B, S, embedding_dim)
        embedded = self.embedding(src) * self.emb_scale   # COMPARISON: * emb_scale

        # Apply dropout during training
        embedded = self.embedding_dropout(embedded)

        # Pack variable-length sequences.
        # PyTorch requires sequence lengths on the CPU.
        packed_embeddings = pack_padded_sequence(

            embedded,

            src_lengths.cpu(),

            batch_first=True,

            # Input sequences do not need to be sorted
            enforce_sorted=False
        )

        # Process only valid sequence positions
        packed_outputs, encoder_hidden = self.rnn(
            packed_embeddings
        )

        # Convert packed outputs back into a padded tensor
        encoder_outputs, _ = pad_packed_sequence(

            packed_outputs,

            batch_first=True,

            # Preserve the original source batch length
            total_length=src.shape[1]
        )

        return encoder_outputs, encoder_hidden


# ---- notebook cell 28: RNNDecoder (unchanged unless marked COMPARISON)
class RNNDecoder(nn.Module):
    """
    Vanilla RNN decoder without attention.

    The decoder generates headline tokens using the
    previous target token and decoder hidden state.

    Parameters
    ----------
    embedding_matrix : np.ndarray
        Pretrained target FastText embedding matrix.

    hidden_dim : int
        Dimension of recurrent hidden states.

    num_layers : int
        Number of stacked recurrent layers.

    dropout : float
        Dropout probability.

    freeze_embeddings : bool
        Whether pretrained embeddings remain frozen.

    pad_idx : int
        Padding token index.
    """

    def __init__(
        self,
        embedding_matrix,
        hidden_dim=256,
        num_layers=1,
        dropout=0.3,
        freeze_embeddings=True,
        pad_idx=0,
        emb_scale=1.0              # COMPARISON
    ):

        super().__init__()
        self.emb_scale = emb_scale  # COMPARISON

        # Store decoder configuration
        self.vocab_size = embedding_matrix.shape[0]
        self.embedding_dim = embedding_matrix.shape[1]
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.pad_idx = pad_idx

        # Convert the pretrained embedding matrix into a tensor
        embedding_weights = torch.tensor(
            embedding_matrix,
            dtype=torch.float32
        )

        # Initialize pretrained target embeddings
        self.embedding = nn.Embedding.from_pretrained(

            embeddings=embedding_weights,

            freeze=freeze_embeddings,

            padding_idx=pad_idx
        )

        # Apply dropout to target embeddings
        self.embedding_dropout = nn.Dropout(dropout)

        # Vanilla recurrent neural network
        self.rnn = nn.RNN(

            input_size=self.embedding_dim,

            hidden_size=self.hidden_dim,

            num_layers=self.num_layers,

            nonlinearity="tanh",

            batch_first=True,

            dropout=dropout if num_layers > 1 else 0.0,

            bidirectional=False
        )

        # Map each hidden state to the target vocabulary
        self.output_layer = nn.Linear(

            in_features=self.hidden_dim,

            out_features=self.vocab_size
        )


    def forward(self, input_tokens, hidden):
        """
        Perform decoder forward propagation.

        Parameters
        ----------
        input_tokens : torch.Tensor
            Target token IDs.

            Shape (B,) for a single decoding step or
            (B, T) for a sequence of decoding steps.

        hidden : torch.Tensor
            Previous decoder hidden state.

            Shape: (L, B, H).

        Returns
        -------
        logits : torch.Tensor
            Unnormalized target vocabulary scores.

            Shape: (B, T, V).

        hidden : torch.Tensor
            Updated decoder hidden state.

            Shape: (L, B, H).
        """

        # Add a sequence dimension for single-token input
        if input_tokens.dim() == 1:
            input_tokens = input_tokens.unsqueeze(1)

        # Convert token IDs into embeddings
        # Shape: (B, T) -> (B, T, E)
        embedded = self.embedding(input_tokens) * self.emb_scale   # COMPARISON

        # Apply dropout during training
        embedded = self.embedding_dropout(embedded)

        # Process the input embeddings and previous hidden state
        # Output shape: (B, T, H)
        rnn_outputs, hidden = self.rnn(
            embedded,
            hidden
        )

        # Convert hidden representations into vocabulary logits
        # Shape: (B, T, H) -> (B, T, V)
        logits = self.output_layer(rnn_outputs)

        return logits, hidden


# ---- notebook cell 32: ConfigurableDotProductAttention (unchanged unless marked COMPARISON)
class ConfigurableDotProductAttention(nn.Module):
    """
    Dot-product attention with optional score scaling.

    scaled=False:
        Standard unscaled dot-product attention.

    scaled=True:
        Dot-product scores divided by sqrt(hidden_dim).

    Neither formulation introduces trainable parameters.
    """

    def __init__(self, scaled=False):

        super().__init__()

        self.scaled = scaled


    def forward(
        self,
        decoder_hidden,
        encoder_outputs,
        src_mask
    ):

        # Use the top decoder hidden state as the query
        query = decoder_hidden[-1]

        hidden_dim = query.shape[-1]

        # Verify compatible hidden dimensions
        if hidden_dim != encoder_outputs.shape[-1]:
            raise ValueError(
                "Encoder and decoder hidden dimensions must match."
            )

        # Verify padding-mask dimensions
        if src_mask.shape != encoder_outputs.shape[:2]:
            raise ValueError("Invalid source mask dimensions.")

        # Every article must contain at least one valid token
        if not src_mask.any(dim=1).all():
            raise ValueError("Entirely padded source sequence.")

        # Calculate dot-product attention scores
        scores = torch.bmm(

            encoder_outputs,

            query.unsqueeze(-1)

        ).squeeze(-1)

        # Apply optional attention scaling
        if self.scaled:

            scores = scores / math.sqrt(hidden_dim)

        # Mask padding positions before softmax
        scores = scores.masked_fill(

            ~src_mask,

            float("-inf")
        )

        # Calculate normalized attention weights
        attention_weights = torch.softmax(

            scores,

            dim=-1
        )

        # Calculate the weighted source context
        context = torch.bmm(

            attention_weights.unsqueeze(1),

            encoder_outputs

        ).squeeze(1)

        return context, attention_weights


# ---- notebook cell 34: AttentionRNNDecoder (unchanged unless marked COMPARISON)
class AttentionRNNDecoder(nn.Module):
    """
    Vanilla RNN decoder with configurable attention
    and stacked recurrent layers.

    Parameters
    ----------
    embedding_matrix : np.ndarray
        Pretrained target FastText embedding matrix.

    hidden_dim : int
        Dimension of recurrent hidden states.

    num_layers : int
        Number of stacked decoder RNN layers.

    dropout : float
        Dropout probability.

    scaled_attention : bool
        Whether attention scores are scaled by sqrt(hidden_dim).

    freeze_embeddings : bool
        Whether the pretrained embeddings remain frozen.

    pad_idx : int
        Padding token index.
    """

    def __init__(
        self,
        embedding_matrix,
        hidden_dim=256,
        num_layers=1,
        dropout=0.3,
        scaled_attention=True,
        freeze_embeddings=True,
        pad_idx=0,
        emb_scale=1.0,             # COMPARISON
        bahdanau=False             # COMPARISON: additive attention instead of dot-product
    ):

        super().__init__()
        self.emb_scale = emb_scale  # COMPARISON

        # Store model configuration
        self.vocab_size = embedding_matrix.shape[0]
        self.embedding_dim = embedding_matrix.shape[1]
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.scaled_attention = scaled_attention

        # Initialize pretrained FastText embeddings
        embedding_weights = torch.tensor(
            embedding_matrix,
            dtype=torch.float32
        )

        self.embedding = nn.Embedding.from_pretrained(
            embeddings=embedding_weights,
            freeze=freeze_embeddings,
            padding_idx=pad_idx
        )

        # Apply dropout to target token embeddings
        self.embedding_dropout = nn.Dropout(dropout)

        # Reuse the attention mechanism from Section 4.3.1
        self.attention = ConfigurableDotProductAttention(
            scaled=scaled_attention
        ) if not bahdanau else BahdanauAttention(hidden_dim)   # COMPARISON

        # The first RNN layer receives both the target
        # embedding and the attention context.
        self.input_dim = (
            self.embedding_dim + self.hidden_dim
        )

        # Configurable stacked vanilla RNN
        self.rnn = nn.RNN(

            input_size=self.input_dim,

            hidden_size=self.hidden_dim,

            num_layers=self.num_layers,

            nonlinearity="tanh",

            batch_first=True,

            # Dropout between recurrent layers
            dropout=dropout if num_layers > 1 else 0.0,

            bidirectional=False
        )

        # Project the top-layer hidden representation
        # onto the target vocabulary.
        self.output_layer = nn.Linear(
            self.hidden_dim,
            self.vocab_size
        )


    def initialize_hidden(self, encoder_hidden):
        """
        Initialize the hidden states of the decoder layers.

        Parameters
        ----------
        encoder_hidden : torch.Tensor
            Shape: (encoder_layers, B, H).

        Returns
        -------
        decoder_hidden : torch.Tensor
            Shape: (decoder_layers, B, H).
        """

        # Extract the final hidden state of the top
        # encoder layer.
        final_encoder_hidden = encoder_hidden[-1:]

        # Initialize every decoder layer using the
        # final encoder representation.
        decoder_hidden = final_encoder_hidden.repeat(
            self.num_layers,
            1,
            1
        )

        return decoder_hidden


    def forward(
        self,
        input_token,
        hidden,
        encoder_outputs,
        src_mask
    ):
        """
        Perform one autoregressive decoding step.

        Parameters
        ----------
        input_token : torch.Tensor
            Previous target token IDs.
            Shape: (B,).

        hidden : torch.Tensor
            Previous decoder hidden states.
            Shape: (L, B, H).

        encoder_outputs : torch.Tensor
            Encoder hidden representations.
            Shape: (B, S, H).

        src_mask : torch.Tensor
            Source padding mask.
            Shape: (B, S).

        Returns
        -------
        logits : torch.Tensor
            Target vocabulary scores.
            Shape: (B, 1, V).

        hidden : torch.Tensor
            Updated recurrent hidden states.
            Shape: (L, B, H).

        attention_weights : torch.Tensor
            Attention distribution.
            Shape: (B, S).
        """

        # ----------------------------------------------------
        # Step 1: Embed the previous target token
        # ----------------------------------------------------

        # Shape: (B,) -> (B, E)
        embedded = self.embedding(input_token) * self.emb_scale   # COMPARISON: * emb_scale

        embedded = self.embedding_dropout(embedded)

        # ----------------------------------------------------
        # Step 2: Calculate the attention context
        # ----------------------------------------------------

        # Context shape: (B, H)
        # Attention weights shape: (B, S)
        context, attention_weights = self.attention(
            hidden,
            encoder_outputs,
            src_mask
        )

        # ----------------------------------------------------
        # Step 3: Concatenate embedding and context
        # ----------------------------------------------------

        # Shape: (B, E + H)
        combined_input = torch.cat(
            [embedded, context],
            dim=-1
        )

        # Add the sequence dimension required by nn.RNN
        # Shape: (B, 1, E + H)
        combined_input = combined_input.unsqueeze(1)

        # ----------------------------------------------------
        # Step 4: Process the stacked recurrent layers
        # ----------------------------------------------------

        # Output shape: (B, 1, H)
        # Hidden shape: (L, B, H)
        rnn_output, hidden = self.rnn(
            combined_input,
            hidden
        )

        # ----------------------------------------------------
        # Step 5: Predict target vocabulary logits
        # ----------------------------------------------------

        # Shape: (B, 1, V)
        logits = self.output_layer(rnn_output)

        return logits, hidden, attention_weights


# ---- notebook cell 37: Seq2SeqRNN (unchanged unless marked COMPARISON)
class Seq2SeqRNN(nn.Module):
    """
    Configurable vanilla RNN encoder-decoder model.

    Supports:
        - No attention
        - Unscaled dot-product attention
        - Scaled dot-product attention
        - Configurable decoder depth
        - Frozen or trainable embeddings
        - Configurable teacher forcing
        - Greedy autoregressive generation
    """

    def __init__(
        self,
        src_embeddings,
        tgt_embeddings,
        hidden_dim=256,
        encoder_layers=1,
        decoder_layers=1,
        attention_type="none",
        dropout=0.3,
        freeze_embeddings=True,
        pad_idx=0,
        sos_idx=2,
        eos_idx=3,
        emb_scale=1.0              # COMPARISON
    ):

        super().__init__()

        # Verify attention configuration
        valid_attention_types = [
            "none", "unscaled", "scaled",
            "bahdanau"             # COMPARISON
        ]

        if attention_type not in valid_attention_types:
            raise ValueError(
                f"Invalid attention type: {attention_type}"
            )

        # Store model configuration
        self.hidden_dim = hidden_dim
        self.encoder_layers = encoder_layers
        self.decoder_layers = decoder_layers
        self.attention_type = attention_type
        self.use_attention = attention_type != "none"

        self.pad_idx = pad_idx
        self.sos_idx = sos_idx
        self.eos_idx = eos_idx

        self.tgt_vocab_size = tgt_embeddings.shape[0]

        # Construct the encoder
        self.encoder = RNNEncoder(
            embedding_matrix=src_embeddings,
            hidden_dim=hidden_dim,
            num_layers=encoder_layers,
            dropout=dropout,
            freeze_embeddings=freeze_embeddings,
            pad_idx=pad_idx,
            emb_scale=emb_scale    # COMPARISON
        )

        # Construct the appropriate decoder
        if self.use_attention:

            self.decoder = AttentionRNNDecoder(
                embedding_matrix=tgt_embeddings,
                hidden_dim=hidden_dim,
                num_layers=decoder_layers,
                dropout=dropout,
                scaled_attention=(attention_type == "scaled"),
                freeze_embeddings=freeze_embeddings,
                pad_idx=pad_idx,
                emb_scale=emb_scale,                       # COMPARISON
                bahdanau=(attention_type == "bahdanau")    # COMPARISON
            )

        else:

            self.decoder = RNNDecoder(
                embedding_matrix=tgt_embeddings,
                hidden_dim=hidden_dim,
                num_layers=decoder_layers,
                dropout=dropout,
                freeze_embeddings=freeze_embeddings,
                pad_idx=pad_idx,
                emb_scale=emb_scale    # COMPARISON
            )


    def initialize_decoder_hidden(self, encoder_hidden):
        """
        Initialize all decoder layers using the final
        hidden state of the top encoder layer.

        Input shape:  (encoder_layers, B, H)
        Output shape: (decoder_layers, B, H)
        """

        return encoder_hidden[-1:].repeat(
            self.decoder_layers,
            1,
            1
        )


    def decode_step(
        self,
        input_token,
        hidden,
        encoder_outputs,
        src_mask
    ):
        """
        Perform one decoding step using a common interface.

        Returns:
            logits:  (B, 1, V)
            hidden:  (L, B, H)
            weights: (B, S) or None
        """

        if self.use_attention:

            logits, hidden, weights = self.decoder(
                input_token,
                hidden,
                encoder_outputs,
                src_mask
            )

        else:

            logits, hidden = self.decoder(
                input_token,
                hidden
            )

            weights = None

        return logits, hidden, weights


    def select_next_token(self, logits):
        """
        Select the highest-scoring valid target token.

        PAD and SOS are excluded from generated predictions.
        """

        scores = logits[:, -1, :].detach().clone()

        scores[:, self.pad_idx] = float("-inf")
        scores[:, self.sos_idx] = float("-inf")

        return scores.argmax(dim=-1)


    def forward(
        self,
        src,
        src_lengths,
        tgt,
        teacher_forcing_ratio=1.0,
        return_attention=False
    ):
        """
        Forward propagation for training and validation.

        Parameters
        ----------
        src : Tensor
            Source token IDs, shape (B, S).

        src_lengths : Tensor
            Actual source lengths, shape (B,).

        tgt : Tensor
            Complete target sequences including SOS and EOS,
            shape (B, T).

        teacher_forcing_ratio : float
            Probability of supplying the correct reference
            token at each decoding step.

        return_attention : bool
            Whether to return the attention distributions.

        Returns
        -------
        logits : Tensor
            Shape (B, T-1, V).

        attention_weights : Tensor or None
            Shape (B, T-1, S).
        """

        if not 0.0 <= teacher_forcing_ratio <= 1.0:
            raise ValueError(
                "Teacher-forcing ratio must be between 0 and 1."
            )

        # Construct source padding mask
        src_mask = src != self.pad_idx

        # Encode the source article
        encoder_outputs, encoder_hidden = self.encoder(
            src,
            src_lengths
        )

        # Initialize the decoder
        hidden = self.initialize_decoder_hidden(
            encoder_hidden
        )

        # ----------------------------------------------------
        # Efficient baseline processing
        # ----------------------------------------------------

        # Without attention and with full teacher forcing,
        # all reference input tokens can be processed together.
        if (
            not self.use_attention
            and teacher_forcing_ratio == 1.0
        ):

            logits, _ = self.decoder(
                tgt[:, :-1],
                hidden
            )

            return logits, None

        # ----------------------------------------------------
        # Sequential decoding
        # ----------------------------------------------------

        batch_size = src.shape[0]
        target_length = tgt.shape[1]

        # Start decoding with SOS
        current_input = tgt[:, 0]

        output_steps = []
        attention_steps = []

        # Predict every target token after SOS
        for t in range(1, target_length):

            logits, hidden, weights = self.decode_step(
                current_input,
                hidden,
                encoder_outputs,
                src_mask
            )

            output_steps.append(logits)

            if return_attention and weights is not None:
                attention_steps.append(weights)

            # No next input is needed after the last step
            if t == target_length - 1:
                continue

            # Full teacher forcing
            if teacher_forcing_ratio == 1.0:

                current_input = tgt[:, t]

            # Fully autoregressive processing
            elif teacher_forcing_ratio == 0.0:

                current_input = self.select_next_token(logits)

            # Mixed teacher forcing
            else:

                predicted_token = self.select_next_token(
                    logits
                )

                # Independently sample teacher forcing
                # for each example in the batch.
                use_reference = torch.rand(
                    batch_size,
                    device=src.device
                ) < teacher_forcing_ratio

                current_input = torch.where(
                    use_reference,
                    tgt[:, t],
                    predicted_token
                )

        # Combine logits from all decoding steps
        all_logits = torch.cat(
            output_steps,
            dim=1
        )

        # Combine attention distributions if requested
        all_attention = None

        if attention_steps:

            all_attention = torch.stack(
                attention_steps,
                dim=1
            )

        return all_logits, all_attention


    @torch.no_grad()
    def generate(
        self,
        src,
        src_lengths,
        max_new_tokens=25,
        return_attention=False
    ):
        """
        Batched greedy autoregressive headline generation.

        Reference headlines are not used.

        Returns
        -------
        generated_ids : Tensor
            Generated target IDs, shape (B, generated_length).

        attention_weights : Tensor or None
            Attention weights for generated positions.
        """

        self.eval()

        if max_new_tokens < 1:
            raise ValueError(
                "max_new_tokens must be positive."
            )

        batch_size = src.shape[0]
        src_mask = src != self.pad_idx

        # Encode the articles
        encoder_outputs, encoder_hidden = self.encoder(
            src,
            src_lengths
        )

        hidden = self.initialize_decoder_hidden(
            encoder_hidden
        )

        # Initialize every sample with SOS
        current_input = torch.full(
            (batch_size,),
            self.sos_idx,
            dtype=torch.long,
            device=src.device
        )

        # Track sequences that have generated EOS
        finished = torch.zeros(
            batch_size,
            dtype=torch.bool,
            device=src.device
        )

        generated_steps = []
        attention_steps = []

        for _ in range(max_new_tokens):

            logits, hidden, weights = self.decode_step(
                current_input,
                hidden,
                encoder_outputs,
                src_mask
            )

            next_token = self.select_next_token(logits)

            # Previously completed sequences receive PAD
            # instead of additional generated tokens.
            next_token = torch.where(
                finished,
                torch.full_like(next_token, self.pad_idx),
                next_token
            )

            generated_steps.append(next_token)

            if return_attention and weights is not None:

                # Ignore attention after EOS has already
                # been generated for a particular sample.
                weights = weights.masked_fill(
                    finished.unsqueeze(1),
                    0.0
                )

                attention_steps.append(weights)

            # Update termination status
            finished = finished | (
                next_token == self.eos_idx
            )

            # Stop when every sequence has generated EOS
            if finished.all():
                break

            # Feed predictions back into the decoder
            current_input = torch.where(
                finished,
                torch.full_like(next_token, self.pad_idx),
                next_token
            )

        generated_ids = torch.stack(
            generated_steps,
            dim=1
        )

        generated_attention = None

        if attention_steps:

            generated_attention = torch.stack(
                attention_steps,
                dim=1
            )

        return generated_ids, generated_attention


# ---- notebook cell 37: build_model (unchanged unless marked COMPARISON)
def build_model(
    attention_type="none",
    decoder_layers=1,
    hidden_dim=256,
    dropout=0.3,
    freeze_embeddings=True,
    seed=42,
    emb_scale=1.0,      # COMPARISON
    device="cpu"        # COMPARISON (notebook: global device)
):
    """
    Construct a fresh model for an experimental run.

    Resetting the random seed provides reproducible
    initialization for each configuration.
    """

    set_seed(seed)

    model = Seq2SeqRNN(
        src_embeddings=load_matrices()[0],   # COMPARISON (notebook: globals)
        tgt_embeddings=load_matrices()[1],
        hidden_dim=hidden_dim,
        encoder_layers=1,
        decoder_layers=decoder_layers,
        attention_type=attention_type,
        dropout=dropout,
        freeze_embeddings=freeze_embeddings,
        pad_idx=PAD_IDX,
        sos_idx=SOS_IDX,
        eos_idx=EOS_IDX,
        emb_scale=emb_scale     # COMPARISON
    ).to(device)

    return model


# ---- notebook cell 37: MODEL_CONFIGS (unchanged unless marked COMPARISON)
MODEL_CONFIGS = {

    "M1": {
        "attention_type": "none",
        "decoder_layers": 1
    },

    "M2": {
        "attention_type": "unscaled",
        "decoder_layers": 1
    },

    "M3": {
        "attention_type": "scaled",
        "decoder_layers": 1
    },

    # Scaled attention is used provisionally for
    # verifying M4 and M5.
    #
    # The final attention formulation will be selected
    # based on the validation results of M2 and M3.

    "M4": {
        "attention_type": "scaled",
        "decoder_layers": 2
    },

    "M5": {
        "attention_type": "scaled",
        "decoder_layers": 3
    }

}


# ---- notebook cell 63: beam_length_penalty (unchanged unless marked COMPARISON)
def beam_length_penalty(lengths, alpha):

    """
    Calculate the length normalization factor.

    lengths: Generated sequence lengths, including EOS
             when it has been generated.
    alpha:   Length penalty coefficient.
    """

    return ((5.0 + lengths.float()) / 6.0) ** alpha


# ---- notebook cell 63: beam_search_generate (unchanged unless marked COMPARISON)
@torch.inference_mode()
def beam_search_generate(
    model,
    src,
    src_lengths,
    beam_width=4,
    length_penalty=0.6,
    max_new_tokens=25
):

    """
    Generate headlines using batched beam search.

    Each article maintains multiple candidate sequences.

    Completed candidates are retained without generating
    additional tokens or changing their cumulative scores.
    """

    model.eval()

    batch_size = src.size(0)
    current_device = src.device

    K = beam_width

    # --------------------------------------------------------
    # C.1. Encode source sequences
    # --------------------------------------------------------

    src_mask = src != EVAL_PAD_ID

    encoder_outputs, encoder_hidden = model.encoder(
        src,
        src_lengths
    )

    hidden = model.initialize_decoder_hidden(
        encoder_hidden
    )

    # Repeat encoder representations for each beam.
    # (B, S, H) -> (B*K, S, H)

    encoder_outputs = encoder_outputs.repeat_interleave(
        K, dim=0
    )

    src_mask = src_mask.repeat_interleave(
        K, dim=0
    )

    # Hidden shape: (layers, B*K, H)
    hidden = hidden.repeat_interleave(
        K, dim=1
    )

    # --------------------------------------------------------
    # C.2. Initialize candidate sequences
    # --------------------------------------------------------

    sequences = torch.full(
        (batch_size, K, 1),
        EVAL_SOS_ID,
        dtype=torch.long,
        device=current_device
    )

    # Initially, only the first beam is active.
    scores = torch.full(
        (batch_size, K),
        float("-inf"),
        device=current_device
    )

    scores[:, 0] = 0.0

    finished = torch.zeros(
        batch_size,
        K,
        dtype=torch.bool,
        device=current_device
    )

    lengths = torch.zeros(
        batch_size,
        K,
        dtype=torch.long,
        device=current_device
    )

    batch_offsets = (
        torch.arange(
            batch_size,
            device=current_device
        ).unsqueeze(1) * K
    )

    # --------------------------------------------------------
    # C.3. Autoregressive decoding
    # --------------------------------------------------------

    for step in range(max_new_tokens):

        current_input = sequences[:, :, -1].reshape(-1)

        logits, next_hidden, _ = model.decode_step(
            current_input,
            hidden,
            encoder_outputs,
            src_mask
        )

        # Support logits with or without a time dimension.
        if logits.ndim == 3:

            logits = logits[:, -1, :]

        assert logits.ndim == 2

        vocab_size = logits.size(-1)

        log_probs = F.log_softmax(
            logits,
            dim=-1
        ).reshape(
            batch_size,
            K,
            vocab_size
        )

        # Prevent sequence-control tokens from being
        # generated inside the headline.
        log_probs[:, :, EVAL_PAD_ID] = float("-inf")
        log_probs[:, :, EVAL_SOS_ID] = float("-inf")

        # Finished candidates are preserved.
        # Repeated EOS tokens act only as placeholders
        # and are removed during text processing.
        log_probs = log_probs.masked_fill(
            finished.unsqueeze(-1),
            float("-inf")
        )

        log_probs[:, :, EVAL_EOS_ID] = torch.where(
            finished,
            torch.zeros_like(scores),
            log_probs[:, :, EVAL_EOS_ID]
        )

        # Preserve the hidden states of completed beams.
        next_hidden = torch.where(
            finished.reshape(1, -1, 1),
            hidden,
            next_hidden
        )

        # ----------------------------------------------------
        # C.4. Score possible sequence extensions
        # ----------------------------------------------------

        candidate_scores = (
            scores.unsqueeze(-1) + log_probs
        )

        # Increase length only for unfinished candidates.
        candidate_lengths = (
            lengths + (~finished).long()
        )

        normalized_scores = (
            candidate_scores
            / beam_length_penalty(
                candidate_lengths,
                length_penalty
            ).unsqueeze(-1)
        )

        # Retain the K highest-ranked candidates.
        _, top_indices = normalized_scores.reshape(
            batch_size, -1
        ).topk(
            K,
            dim=-1
        )

        parent_beams = top_indices // vocab_size
        next_tokens = top_indices % vocab_size

        # Preserve the unnormalized cumulative scores
        # for subsequent decoding steps.
        scores = candidate_scores.reshape(
            batch_size, -1
        ).gather(
            1,
            top_indices
        )

        # ----------------------------------------------------
        # C.5. Update candidate sequences
        # ----------------------------------------------------

        sequence_length = sequences.size(-1)

        sequences = sequences.gather(
            1,
            parent_beams.unsqueeze(-1).expand(
                -1, -1, sequence_length
            )
        )

        sequences = torch.cat(
            [
                sequences,
                next_tokens.unsqueeze(-1)
            ],
            dim=-1
        )

        lengths = candidate_lengths.gather(
            1,
            parent_beams
        )

        finished = (
            finished.gather(1, parent_beams)
            | (next_tokens == EVAL_EOS_ID)
        )

        # Reorder decoder states according to the
        # selected parent beams.
        flat_parent_indices = (
            batch_offsets + parent_beams
        ).reshape(-1)

        hidden = next_hidden.index_select(
            1,
            flat_parent_indices
        )

        # Stop if every beam for every article has ended.
        if finished.all():

            break

    # --------------------------------------------------------
    # C.6. Select the best final candidate
    # --------------------------------------------------------

    final_scores = (
        scores
        / beam_length_penalty(
            lengths,
            length_penalty
        )
    )

    best_beams = final_scores.argmax(dim=1)

    best_sequences = sequences[
        torch.arange(
            batch_size,
            device=current_device
        ),
        best_beams
    ]

    # Remove the initial SOS.
    return best_sequences[:, 1:].cpu()


# ============================================================
# COMPARISON: Bahdanau (additive) attention, same interface as ConfigurableDotProductAttention
# ============================================================

class BahdanauAttention(nn.Module):
    """score(h_i, s) = v^T tanh(W1 h_i + W2 s), attn_dim = hidden_dim. Query s = decoder_hidden[-1]
    (previous top decoder state), the same query and padding mask as ConfigurableDotProductAttention."""

    def __init__(self, hidden_dim):
        super().__init__()
        self.W1 = nn.Linear(hidden_dim, hidden_dim, bias=False)   # encoder states
        self.W2 = nn.Linear(hidden_dim, hidden_dim, bias=True)    # decoder query
        self.v = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, decoder_hidden, encoder_outputs, src_mask):
        query = decoder_hidden[-1]                                                 # (B, H)
        if src_mask.shape != encoder_outputs.shape[:2]:
            raise ValueError("Invalid source mask dimensions.")
        scores = self.v(torch.tanh(self.W1(encoder_outputs)
                                   + self.W2(query).unsqueeze(1))).squeeze(-1)    # (B, S)
        scores = scores.masked_fill(~src_mask, float("-inf"))
        attention_weights = torch.softmax(scores, dim=-1)
        context = torch.bmm(attention_weights.unsqueeze(1), encoder_outputs).squeeze(1)
        return context, attention_weights


# ============================================================
# COMPARISON: D2 decoding = the shared decoder comparison/common/d2.py (one beam search, blocking rule
# and <UNK> replacement for every model). d2_beam_decode only runs her model one step at a time.
# ============================================================

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.d2 import CASE_VARIANTS, set_case_variants, banned_next_tokens, to_words  # noqa: E402,F401
from common import d2 as shared_d2  # noqa: E402


@torch.no_grad()
def d2_beam_decode(model, src, src_lengths, beam_size, max_len=25, length_penalty=1.0,
                   block_repeat=False, block_adjacent=False):
    """ONE article: src (1, S), her encoder / decode_step inside comparison/common/d2.py beam_search.
    Returns (token ids incl. final <EOS> if any, attention argmax per token, attention entropy per token)."""
    model.eval()
    src_mask = src != model.pad_idx
    encoder_outputs, encoder_hidden = model.encoder(src, src_lengths)
    st = {"h": model.initialize_decoder_hidden(encoder_hidden)}

    def step(prev_tokens, keep_rows):
        if keep_rows is not None:
            st["h"] = st["h_new"][:, torch.tensor(keep_rows, device=src.device)]
        n = len(prev_tokens)
        prev = torch.tensor(prev_tokens, device=src.device)
        logits, st["h_new"], w = model.decode_step(prev, st["h"], encoder_outputs.expand(n, -1, -1),
                                                   src_mask.expand(n, -1))
        logp = torch.log_softmax(logits[:, -1, :], dim=-1)
        return logp.cpu().numpy(), w.cpu().numpy(), None

    ids, pos, extra = shared_d2.beam_search(step, beam_size, max_len, length_penalty, block_repeat,
                                            block_adjacent, record=True)
    return ids, pos, [e[0] for e in extra]


# ============================================================
# Checks
# ============================================================

def count_params(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    return trainable, frozen


def run_checks():
    import os
    os.chdir(REPO_ROOT)
    ok = True
    sv, tv = sp.load_vocab("src_vocab.json"), sp.load_vocab("tgt_vocab.json")
    train_df, _, _ = sp.load_datasets()
    batch = sp.collate_fn([sp.HeadlineDataset(train_df.iloc[:8], sv, tv)[i] for i in range(8)])
    src, lengths, tgt = batch
    for name, att, scale in [("R0", "scaled", 1.0), ("R1", "scaled", 13.0),
                             ("R2", "bahdanau", 1.0), ("R3", "bahdanau", 13.0)]:
        model = build_model(attention_type=att, decoder_layers=2, emb_scale=scale)
        t, f = count_params(model)
        print(f"{name} attention={att:<9} emb_scale={scale:<5} trainable {t:,}  frozen {f:,}")
        if name == "R0" and (t, f) != (4_362_745, 15_571_200):
            print("  FAIL R0 must be 4,362,745 / 15,571,200"); ok = False
        model.eval()
        with torch.no_grad():
            logits, attn = model(src, lengths, tgt, return_attention=True)
        mask = (src != PAD_IDX).unsqueeze(1).expand_as(attn)
        good = (tuple(logits.shape) == (8, tgt.size(1) - 1, len(tv))
                and torch.allclose(attn.sum(-1), torch.ones(attn.shape[:2]), atol=1e-5)
                and bool((attn[~mask] == 0).all()))
        print(f"  shapes / attention sums to 1 / zero on padding: {'PASS' if good else 'FAIL'}")
        ok &= good
    # emb_scale 1 is bit-identical to her model; scale s multiplies the embedding outputs
    a = build_model(attention_type="scaled", decoder_layers=2)
    b = build_model(attention_type="scaled", decoder_layers=2, emb_scale=13.0)
    same_w = all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))
    e1 = a.encoder.embedding(src) * a.encoder.emb_scale
    e2 = b.encoder.embedding(src) * b.encoder.emb_scale
    good = same_w and torch.allclose(e2, 13 * e1)
    print(f"emb_scale: same weights for the same seed, outputs x13: {'PASS' if good else 'FAIL'}")
    ok &= good
    # D2 beam: beam 10, no blocking, must contain her greedy-free run without errors; with blocking,
    # no output repeats a word pair or a word twice in a row (any casing)
    set_case_variants(tv)
    a.eval()
    for i in range(3):
        ids, pos, ent = d2_beam_decode(a, src[i:i + 1, :lengths[i]], lengths[i:i + 1], 10, 25, 0.6, True, True)
        words = [t for t in ids if t != EOS_IDX]
        lw = [w for w in words]
        good = (len(ids) == len(pos) == len(ent)
                and len(set(zip(lw, lw[1:]))) == len(lw) - 1 if len(lw) > 1 else True)
        good = good and not any(b in CASE_VARIANTS.get(a_, [a_]) for a_, b in zip(lw, lw[1:]))
        print(f"  D2 beam article {i}: {len(words)} tokens, no repeated pair / adjacent word: "
              f"{'PASS' if good else 'FAIL'}")
        ok &= good
    print("RNN MODEL CHECKS:", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    sys.exit(0 if run_checks() else 1)
