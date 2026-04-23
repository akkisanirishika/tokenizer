from __future__ import annotations

from dataclasses import dataclass, field
import unicodedata
from typing import Dict, Iterable, List, Sequence, Tuple

import regex as re


GPT2_PATTERN = re.compile(
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+",
    flags=re.VERSION1,
)


def bytes_to_unicode() -> Tuple[Dict[int, str], Dict[str, int]]:
    """
    GPT-2 byte encoder/decoder mapping.

    Maps raw bytes 0..255 to a set of visible unicode codepoints, avoiding
    whitespace/control characters so merges stay stable.
    """

    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(
        range(ord("®"), ord("ÿ") + 1)
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    byte_encoder = {b: chr(c) for b, c in zip(bs, cs)}
    byte_decoder = {chr(c): b for b, c in zip(bs, cs)}
    return byte_encoder, byte_decoder


def _get_pairs(symbols: Sequence[str]) -> set[Tuple[str, str]]:
    return set(zip(symbols, symbols[1:]))


def _merge_pair(symbols: Sequence[str], pair: Tuple[str, str]) -> List[str]:
    a, b = pair
    out: List[str] = []
    i = 0
    n = len(symbols)
    while i < n:
        if i < n - 1 and symbols[i] == a and symbols[i + 1] == b:
            out.append(a + b)
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return out


@dataclass
class BPETokenizer:
    """
    Byte-level BPE tokenizer (GPT-2 style).

    Properties:
    - NFKC normalization during training & encoding
    - GPT-2 regex pre-tokenization
    - Byte-level base vocabulary => no unknown tokens
    - Reversible decode: decode(encode(x)) == NFKC(x) (except explicit special tokens)
    """

    vocab_size: int = 50_000
    byte_encoder: Dict[int, str] = field(default_factory=dict)
    byte_decoder: Dict[str, int] = field(default_factory=dict)

    # BPE state
    merges: List[Tuple[str, str]] = field(default_factory=list)
    bpe_ranks: Dict[Tuple[str, str], int] = field(default_factory=dict)
    vocab: Dict[str, int] = field(default_factory=dict)
    id_to_token: Dict[int, str] = field(default_factory=dict)
    cache: Dict[str, List[str]] = field(default_factory=dict)

    # special tokens
    special_tokens: Dict[str, int] = field(default_factory=dict)
    id_to_special: Dict[int, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.byte_encoder or not self.byte_decoder:
            self.byte_encoder, self.byte_decoder = bytes_to_unicode()
        self._init_base_vocab_if_needed()

    def _init_base_vocab_if_needed(self) -> None:
        if self.vocab:
            return
        base = [self.byte_encoder[i] for i in range(256)]
        self.vocab = {tok: i for i, tok in enumerate(base)}
        self.id_to_token = {i: tok for tok, i in self.vocab.items()}

    def _normalize(self, text: str) -> str:
        return unicodedata.normalize("NFKC", text)

    def _pretokenize(self, text: str) -> List[str]:
        return GPT2_PATTERN.findall(text)

    def _byte_encode_piece(self, piece: str) -> str:
        b = piece.encode("utf-8")
        return "".join(self.byte_encoder[bb] for bb in b)

    def _byte_decode_text(self, encoded: str) -> str:
        raw = bytes(self.byte_decoder[ch] for ch in encoded)
        return raw.decode("utf-8", errors="strict")

    def _bpe(self, token: str) -> List[str]:
        if token in self.cache:
            return self.cache[token]

        symbols: List[str] = list(token)
        if len(symbols) == 1:
            self.cache[token] = symbols
            return symbols

        pairs = _get_pairs(symbols)
        if not pairs:
            self.cache[token] = symbols
            return symbols

        while True:
            ranked = [(self.bpe_ranks.get(p), p) for p in pairs]
            ranked = [(r, p) for (r, p) in ranked if r is not None]
            if not ranked:
                break
            _, best = min(ranked, key=lambda x: x[0])
            symbols = _merge_pair(symbols, best)
            if len(symbols) == 1:
                break
            pairs = _get_pairs(symbols)

        self.cache[token] = symbols
        return symbols

    def train(self, texts: Iterable[str], vocab_size: int | None = None) -> None:
        """
        Train BPE merges on an iterable of text documents.

        After training, `encode` and `decode` are ready to use.
        """

        if vocab_size is not None:
            self.vocab_size = int(vocab_size)
        if self.vocab_size < 256:
            raise ValueError("vocab_size must be >= 256 for byte-level base vocab")

        # Count pre-tokenized "words" (pieces) as in GPT-2.
        word_freq: Dict[Tuple[str, ...], int] = {}
        for doc in texts:
            doc = self._normalize(doc)
            for piece in self._pretokenize(doc):
                enc = self._byte_encode_piece(piece)
                w = tuple(enc)  # sequence of base symbols (unicode chars)
                word_freq[w] = word_freq.get(w, 0) + 1

        merges: List[Tuple[str, str]] = []
        vocab_target = self.vocab_size

        # Iteratively add merges until reaching vocab_target.
        # Vocab size evolves as base(256) + merges_added.
        while 256 + len(merges) < vocab_target:
            pair_counts: Dict[Tuple[str, str], int] = {}
            for w, freq in word_freq.items():
                if len(w) < 2:
                    continue
                prev = w[0]
                for sym in w[1:]:
                    pair = (prev, sym)
                    pair_counts[pair] = pair_counts.get(pair, 0) + freq
                    prev = sym

            if not pair_counts:
                break

            best_pair = max(pair_counts.items(), key=lambda kv: kv[1])[0]
            merges.append(best_pair)

            # Apply merge across all words.
            new_word_freq: Dict[Tuple[str, ...], int] = {}
            for w, freq in word_freq.items():
                merged = tuple(_merge_pair(list(w), best_pair))
                new_word_freq[merged] = new_word_freq.get(merged, 0) + freq
            word_freq = new_word_freq

        self.merges = merges
        self.bpe_ranks = {pair: i for i, pair in enumerate(self.merges)}
        self.cache.clear()

        # Build vocab: base(256) + merged tokens in merge order.
        self._init_base_vocab_if_needed()
        next_id = 256
        for a, b in self.merges:
            tok = a + b
            if tok not in self.vocab:
                self.vocab[tok] = next_id
                self.id_to_token[next_id] = tok
                next_id += 1

        # Re-attach specials (keep their ids stable if already added).
        if self.special_tokens:
            max_regular = max(self.vocab.values(), default=-1)
            # Ensure no overlap and rebuild reverse map from scratch.
            new_id_to_special: Dict[int, str] = {}
            for s, sid in list(self.special_tokens.items()):
                if sid <= max_regular and self.id_to_token.get(sid) != s:
                    sid = max_regular + 1
                    max_regular += 1
                    self.special_tokens[s] = sid
                new_id_to_special[sid] = s
            self.id_to_special = new_id_to_special

    def add_special_token(self, token: str) -> int:
        """
        Register a special token that should be treated as indivisible in encode/decode.
        Returns its token id.
        """

        if token in self.special_tokens:
            return self.special_tokens[token]

        used_ids = set(self.vocab.values()) | set(self.special_tokens.values())
        next_id = 0
        if used_ids:
            next_id = max(used_ids) + 1
        self.special_tokens[token] = next_id
        self.id_to_special[next_id] = token
        return next_id

    def _split_on_specials(self, text: str) -> List[Tuple[str, bool]]:
        """
        Split text into [(segment, is_special)] where special segments are exact special tokens.
        """

        if not self.special_tokens:
            return [(text, False)]

        # Longest-first to avoid partial matches.
        specials = sorted(self.special_tokens.keys(), key=len, reverse=True)
        pat = "(" + "|".join(re.escape(s) for s in specials) + ")"
        parts = re.split(pat, text)
        out: List[Tuple[str, bool]] = []
        for p in parts:
            if not p:
                continue
            out.append((p, p in self.special_tokens))
        return out

    def encode(self, text: str) -> List[int]:
        """
        Encode text into token ids.

        Guarantee: no unknown tokens (byte-level fallback).
        """

        text = self._normalize(text)
        ids: List[int] = []
        for segment, is_special in self._split_on_specials(text):
            if is_special:
                ids.append(self.special_tokens[segment])
                continue

            for piece in self._pretokenize(segment):
                enc = self._byte_encode_piece(piece)
                bpe_pieces = self._bpe(enc)
                for bp in bpe_pieces:
                    tid = self.vocab.get(bp)
                    if tid is None:
                        # Should not happen if vocab has base bytes; fallback to bytes.
                        for ch in bp:
                            ids.append(self.vocab[ch])
                    else:
                        ids.append(tid)
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        """
        Decode token ids back into text.

        Guarantee: fully reversible w.r.t. normalization:
        decode(encode(x)) == NFKC(x), unless x contains user-added special tokens.
        """

        out_parts: List[str] = []
        byte_buf: List[str] = []

        def flush_bytes() -> None:
            if not byte_buf:
                return
            out_parts.append(self._byte_decode_text("".join(byte_buf)))
            byte_buf.clear()

        for tid in ids:
            if tid in self.id_to_special:
                flush_bytes()
                out_parts.append(self.id_to_special[tid])
                continue

            tok = self.id_to_token.get(int(tid))
            if tok is None:
                raise ValueError(f"Unknown token id in decode: {tid}")
            byte_buf.append(tok)

        flush_bytes()
        return "".join(out_parts)

