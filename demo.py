from bpe_tokenizer import BPETokenizer

import sys


def main() -> None:
    # Ensure Windows terminals can print Chinese/emoji reliably.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    tok = BPETokenizer(vocab_size=5000)
    tok.add_special_token("<|pad|>")
    tok.add_special_token("<|eot|>")
    tok.train(["your training text here"], vocab_size=5000)

    ids = tok.encode("Hello 中文 <|eot|>")
    text = tok.decode(ids)
    print(ids)
    print(text)


if __name__ == "__main__":
    main()

