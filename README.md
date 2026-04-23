# Byte-Level BPE Tokenizer (Python)

A from-scratch Byte Pair Encoding (BPE) tokenizer with:

- NFKC normalization
- GPT-2 style regex pre-tokenization
- Byte-level base vocabulary (256 symbols, no unknown tokens)
- Merge training
- Special token support
- Full reversible encode/decode pipeline

## Features

- `train(texts, vocab_size)` learns BPE merges from text
- `encode(text)` converts text to token IDs
- `decode(ids)` converts token IDs back to text
- `add_special_token(token)` registers atomic special tokens

Roundtrip guarantee:

- `decode(encode(x)) == NFKC(x)` (except intentional special token handling)

## Requirements

- Python 3.10+ (tested on 3.13)
- `regex` package

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Quick Start

Run the demo:

```bash
python demo.py
```

Run tests:

```bash
python test_tokenizer.py
```

You should see:

- Demo output with token IDs and reconstructed text
- `All tests passed.` from the test script

## Example Usage

```python
from bpe_tokenizer import BPETokenizer

tok = BPETokenizer(vocab_size=5000)
tok.add_special_token("<|pad|>")
tok.add_special_token("<|eot|>")
tok.train(["your training text here"], vocab_size=5000)

ids = tok.encode("Hello 中文 <|eot|>")
text = tok.decode(ids)
print(ids)
print(text)
```

