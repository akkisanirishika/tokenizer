import unicodedata

from bpe_tokenizer import BPETokenizer


def nfkc(s: str) -> str:
    return unicodedata.normalize("NFKC", s)


def roundtrip(tok: BPETokenizer, s: str) -> None:
    ids = tok.encode(s)
    back = tok.decode(ids)
    assert back == nfkc(s), (s, ids, back, nfkc(s))


def main() -> None:
    # Mixed corpus so merges learn across scripts/symbols/code.
    corpus = [
        "Hello, world! This is a test.",
        "Don't tokenize me badly: I'm testing contractions.",
        "中文测试：我喜欢自然语言处理。",
        "Emoji test: 😅👍🏽✨ — skin tones and ZWJ-ish sequences.",
        "Code: def f(x): return x**2  # Python",
        "JS: const x = (a, b) => a + b; // arrow",
        "Whitespace:\n\tindent  \nmultiple   spaces",
    ]

    tok = BPETokenizer(vocab_size=2000)
    tok.add_special_token("<|pad|>")
    tok.add_special_token("<|eot|>")
    tok.train(corpus, vocab_size=2000)

    samples = [
        "Hello, world!",
        "naïve café — ﬁ ligature",  # NFKC will change ligature forms
        "中文测试：我喜欢自然语言处理。",
        "😅👍🏽✨",
        "def hello(name):\n    print(f'hi {name}')\n",
        "mix: English中文 + symbols ©™✓",
        "specials: <|pad|> and <|eot|> stay intact",
        "edge:   multiple spaces\tand tabs\nand newlines\n",
    ]

    for s in samples:
        roundtrip(tok, s)

    # Show "no unknown tokens" implicitly by ensuring every id decodes.
    for s in samples:
        ids = tok.encode(s)
        _ = tok.decode(ids)

    print("All tests passed.")


if __name__ == "__main__":
    main()

