#!/usr/bin/env bash
# Download FastText crawl-300d-2M-subword (about 7 GB zip) into embeddings/raw/.
# Run from rnn_seq2seq/:  bash scripts/download_fasttext.sh
# Resumable (curl -C -). Keeps only the .bin, which has words + subword n-grams.
set -euo pipefail

RAW=embeddings/raw
mkdir -p "$RAW"

if [ ! -f "$RAW/crawl-300d-2M-subword.bin" ]; then
  curl -L -C - -o "$RAW/crawl-300d-2M-subword.zip" \
    https://dl.fbaipublicfiles.com/fasttext/vectors-english/crawl-300d-2M-subword.zip
  unzip -o "$RAW/crawl-300d-2M-subword.zip" crawl-300d-2M-subword.bin -d "$RAW/"
  rm -f "$RAW/crawl-300d-2M-subword.zip"
fi

ls -lh "$RAW"
