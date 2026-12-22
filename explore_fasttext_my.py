import argparse
import os
import unicodedata
from typing import Dict, Optional

import numpy as np


# -----------------------------
# Myanmar Unicode normalization
# -----------------------------

def normalize_my(text: str, use_myanmartools: bool = False) -> str:
    """Normalize Myanmar text for consistent lookup.

    Notes (see print_notes() for details):
    - Always decode/handle as UTF-8 (not bytes, not legacy code pages).
    - Apply Unicode NFC normalization to compose decomposed sequences.
    - Myanmar script in the wild may appear as Zawgyi-encoded text (a
      non-Unicode encoding that occupies the same codepoints visually but with
      different byte/char sequences). Zawgyi MUST be converted to Unicode
      before lookup; otherwise you will get false OOVs or wrong vectors.
      If `use_myanmartools` is True and the `myanmartools` package is
      available, we detect and convert Zawgyi -> Unicode automatically.
    """
    if not isinstance(text, str):
        text = str(text)

    # Strip surrounding whitespace/newlines.
    text = text.strip()

    # Optional Zawgyi detection/conversion (requires `pip install myanmartools`).
    if use_myanmartools:
        try:
            from myanmartools import ZawgyiDetector  # type: ignore

            detector = ZawgyiDetector()
            score = detector.get_zawgyi_probability(text)
            # score is typically 0..1; >0.8 is a common threshold.
            if score > 0.8:
                try:
                    # ICU-based converter (common in myanmartools setups)
                    from icu import Transliterator  # type: ignore

                    converter = Transliterator.createInstance("Zawgyi-my")
                    text = converter.transliterate(text)
                except Exception:
                    # Fallback: try pyicu name variant or skip if unavailable.
                    pass
        except Exception:
            # If tools are not installed, fall back silently; user can pre-convert.
            pass

    # Unicode normalization (NFC is a safe default for Myanmar).
    text = unicodedata.normalize("NFC", text)
    return text


# -----------------------------
# Vector utilities
# -----------------------------

def l2_norm(vec: np.ndarray) -> float:
    return float(np.linalg.norm(vec))


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity with safe handling for zero-norm vectors."""
    a = np.asarray(a, dtype=np.float32).ravel()
    b = np.asarray(b, dtype=np.float32).ravel()
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0.0 or nb == 0.0:
        # Undefined cosine; return 0.0 safely (alternatively could return nan).
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def format_vector(vec: np.ndarray, decimals: int = 4, preview: Optional[int] = None) -> str:
    vec = np.asarray(vec, dtype=np.float32).ravel()
    if preview is not None and preview < vec.size:
        head = np.round(vec[:preview], decimals)
        return (
            np.array2string(head, precision=decimals, separator=", ", floatmode="fixed")
            + f" ... ({vec.size} dims total)"
        )
    rounded = np.round(vec, decimals)
    return np.array2string(rounded, precision=decimals, separator=", ", floatmode="fixed")


# -----------------------------
# Loaders
# -----------------------------

class FastTextVecModel:
    """Minimal .vec/.vec.gz loader (word -> vector) using NumPy only.

    This does NOT provide FastText subword vectors for OOV words; it only
    knows words present in the .vec vocabulary. Use a .bin model with the
    `fasttext` Python package for true subword/OOV support.
    """

    def __init__(self, path: str, limit: Optional[int] = None):
        self.path = path
        self.vectors: Dict[str, np.ndarray] = {}
        self.dim: int = 0
        self._load(limit=limit)

    def _open(self, path: str):
        # Use utf-8-sig to gracefully strip a UTF-8 BOM if present.
        if path.endswith(".gz"):
            import gzip

            return gzip.open(path, "rt", encoding="utf-8-sig", errors="strict")
        return open(path, "r", encoding="utf-8-sig", errors="strict")

    def _load(self, limit: Optional[int] = None) -> None:
        with self._open(self.path) as f:
            header = f.readline()
            parts = header.rstrip("\n").split()
            # Header is usually: "<vocab_size> <dim>"
            start_at_data = False
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                self.dim = int(parts[1])
            else:
                # Some .vec files have no header; treat first line as data.
                start_at_data = True
                self.dim = 0  # inferred on first data line

            def handle_line(line: str) -> None:
                line = line.rstrip("\n")
                if not line:
                    return
                pieces = line.rstrip().split(" ")
                if self.dim == 0:
                    # Infer dim from first data line (normal case: word + dim floats).
                    self.dim = len(pieces) - 1
                if self.dim <= 0:
                    return
                vec_parts = pieces[1:]
                if len(vec_parts) != self.dim:
                    # Try to recover: word may contain spaces.
                    # Assume the last self.dim tokens are the vector.
                    if len(pieces) > self.dim:
                        vec_parts = pieces[-self.dim :]
                        word = " ".join(pieces[: -self.dim])
                    else:
                        return
                else:
                    word = pieces[0]
                try:
                    vec = np.asarray(vec_parts, dtype=np.float32)
                except ValueError:
                    return
                if vec.shape != (self.dim,):
                    return
                self.vectors[word] = vec

            if start_at_data:
                handle_line(header)

            for i, line in enumerate(f):
                if limit is not None and i >= limit:
                    break
                handle_line(line)

    def get_dimension(self) -> int:
        return self.dim

    def get_words(self):
        return list(self.vectors.keys())

    def get_word_vector(self, word: str) -> np.ndarray:
        vec = self.vectors.get(word)
        if vec is None:
            # .vec has no subword model; return zeros to make OOV explicit.
            return np.zeros(self.dim, dtype=np.float32)
        return vec

    def has_word(self, word: str) -> bool:
        return word in self.vectors


class FastTextBinModel:
    """Wrapper around the `fasttext` Python package for .bin models."""

    def __init__(self, path: str):
        import fasttext  # type: ignore

        # Suppress fasttext's noisy load_model warning banner if present.
        if hasattr(fasttext.FastText, "eprint"):
            fasttext.FastText.eprint = lambda *args, **kwargs: None
        self.model = fasttext.load_model(path)
        # Cache vocab for has_word checks (get_words() can be large but is fine here).
        self._vocab = set(self.model.get_words())

    def get_dimension(self) -> int:
        return int(self.model.get_dimension())

    def get_words(self):
        return list(self._vocab)

    def get_word_vector(self, word: str) -> np.ndarray:
        # For .bin models this returns a synthesized vector for OOV words too
        # (using subword n-grams), which is a key advantage of FastText.
        return np.asarray(self.model.get_word_vector(word), dtype=np.float32)

    def has_word(self, word: str) -> bool:
        return word in self._vocab


def load_model(
    model_path: Optional[str],
    hf_repo: Optional[str],
    hf_filename: Optional[str],
    limit: Optional[int],
):
    """Load a FastText model from a local path or Hugging Face Hub."""
    resolved_path = model_path

    if resolved_path is None and hf_repo:
        from huggingface_hub import hf_hub_download

        filename = hf_filename or "model.bin"
        print(f"Downloading from Hugging Face: repo={hf_repo!r}, filename={filename!r}")
        resolved_path = hf_hub_download(repo_id=hf_repo, filename=filename)
        print(f"Downloaded to: {resolved_path}")

    if resolved_path is None:
        raise ValueError("Provide --model-path or --hf-repo.")

    if not os.path.exists(resolved_path):
        raise FileNotFoundError(f"Model file not found: {resolved_path}")

    lower = resolved_path.lower()
    if lower.endswith(".bin"):
        print(f"Loading FastText .bin model via fasttext package: {resolved_path}")
        return FastTextBinModel(resolved_path), resolved_path, "bin"
    if lower.endswith(".vec") or lower.endswith(".vec.gz") or lower.endswith(".txt"):
        print(f"Loading FastText .vec vectors via NumPy reader: {resolved_path}")
        return FastTextVecModel(resolved_path, limit=limit), resolved_path, "vec"

    # Default: try bin first, then vec.
    try:
        return FastTextBinModel(resolved_path), resolved_path, "bin"
    except Exception:
        return FastTextVecModel(resolved_path, limit=limit), resolved_path, "vec"


# -----------------------------
# Reporting
# -----------------------------

def print_notes() -> None:
    notes = r"""
=== Notes: UTF-8 / Myanmar Unicode / Zawgyi / OOV ===

1) Encoding (UTF-8):
   - Always read/write Myanmar text as UTF-8. In Python, open files with
     encoding="utf-8" and avoid legacy code pages. The source code itself
     should be saved as UTF-8 (this script is).

2) Myanmar Unicode normalization:
   - Myanmar uses combining marks and multiple codepoint sequences that can
     look identical. Normalize with Unicode NFC (unicodedata.normalize("NFC", s))
     before lookup so equivalent strings match the same vocabulary key.
   - Also strip whitespace/newlines. Casefolding is not relevant for Myanmar
     script (no upper/lower case), unlike Latin scripts.

3) Zawgyi vs Unicode:
   - "Zawgyi" is a legacy non-Unicode font/encoding for Burmese that reuses
     code points in incompatible ways. The same visual word can be different
     bytes/characters in Zawgyi vs Unicode, causing false OOVs or wrong matches.
   - If your input may be Zawgyi, detect and convert to Unicode BEFORE
     normalization/lookup (e.g., myanmartools + ICU/pyicu Zawgyi->Unicode
     transliterator, or the 'uconv'/'pyidaungsu' tools). This script supports
     optional detection via --normalize-myanmar when myanmartools is installed.

4) Out-of-vocabulary (OOV) / subword behavior:
   - .bin (FastText model): supports subword (character n-gram) vectors, so it
     can produce a vector even for OOV/unseen words by composing n-grams.
     This is especially helpful for Myanmar due to rich morphology/spelling
     variation. We still report whether the exact token is in the trained vocab.
   - .vec (text vectors): plain word->vector table. True OOV words are NOT
     represented (no subwords). This script returns a zero vector and marks
     them as OOV when using a .vec model.
""".strip()
    print(notes)
    print()


def describe_word(model, word: str, normalize: bool = False, preview: Optional[int] = 10) -> np.ndarray:
    original = word
    lookup = normalize_my(word) if normalize else word
    vec = np.asarray(model.get_word_vector(lookup), dtype=np.float32)
    in_vocab = model.has_word(lookup) if hasattr(model, "has_word") else None

    print(f"Word: {original!r}")
    if lookup != original:
        print(f"  Normalized lookup form: {lookup!r}")
    if in_vocab is True:
        print("  Vocab: in-vocabulary")
    elif in_vocab is False:
        print("  Vocab: OOV (not in trained vocab; .bin models may still synthesize a subword vector)")
    print(f"  Shape: {vec.shape}")
    print(f"  L2 norm: {l2_norm(vec):.6f}")
    print(f"  Vector (rounded to 4 dp, preview={preview}): {format_vector(vec, decimals=4, preview=preview)}")
    print()
    return vec


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Explore pretrained Myanmar (Burmese) FastText embeddings."
    )
    parser.add_argument(
        "--model-path",
        default=os.environ.get("FASTTEXT_MY_MODEL"),
        help="Path to a local FastText model (.bin or .vec/.vec.gz). "
        "Can also be set via FASTTEXT_MY_MODEL env var.",
    )
    parser.add_argument(
        "--hf-repo",
        default=os.environ.get("FASTTEXT_HF_REPO", "facebook/fasttext-my-vectors"),
        help="Hugging Face repo id to download from (default: facebook/fasttext-my-vectors).",
    )
    parser.add_argument(
        "--hf-filename",
        default=os.environ.get("FASTTEXT_HF_FILENAME", "model.bin"),
        help="Filename inside the HF repo (default: model.bin).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="(For .vec only) limit number of vectors loaded, for quick tests.",
    )
    parser.add_argument(
        "--normalize-myanmar",
        action="store_true",
        help="Apply Unicode NFC normalization (and optional Zawgyi detection if available).",
    )
    parser.add_argument(
        "--preview",
        type=int,
        default=10,
        help="How many vector values to preview per word (0 = full vector). Default: 10.",
    )
    parser.add_argument(
        "--full-vector",
        action="store_true",
        help="Print the full vector (overrides --preview).",
    )
    args = parser.parse_args()

    print_notes()

    model_path = args.model_path
    hf_repo = args.hf_repo if model_path is None else None
    hf_filename = args.hf_filename if model_path is None else None

    try:
        model, resolved_path, kind = load_model(
            model_path=model_path,
            hf_repo=hf_repo,
            hf_filename=hf_filename,
            limit=args.limit,
        )
    except Exception as e:
        print(f"Error loading model: {e}")
        print()
        print("How to provide a model:")
        print("  1) Local .bin (recommended, supports subwords/OOV):")
        print("       python explore_fasttext_my.py --model-path path/to/cc.my.300.bin")
        print("  2) Download from Hugging Face (requires internet + huggingface_hub):")
        print("       python explore_fasttext_my.py --hf-repo facebook/fasttext-my-vectors --hf-filename model.bin")
        print("  3) Local .vec/.vec.gz (no subword OOV):")
        print("       python explore_fasttext_my.py --model-path path/to/cc.my.300.vec.gz")
        raise SystemExit(1)

    dim = model.get_dimension()
    vocab = model.get_words()
    vocab_size = len(vocab)

    print("=== Model info ===")
    print(f"Source: {resolved_path}")
    print(f"Format: {kind}")
    print(f"Embedding dimension / vector shape: ({dim},)")
    print(f"Vocabulary size: {vocab_size}")
    print()

    # 5 Myanmar (Unicode) words to inspect.
    words = ["မြန်မာ", "ဘာသာ", "စာ", "ကျောင်း", "ကွန်ပျူတာ"]
    preview = None if args.full_vector else args.preview
    if preview == 0:
        preview = None

    print("=== Word vectors (5 Myanmar words) ===")
    for w in words:
        describe_word(model, w, normalize=args.normalize_myanmar, preview=preview)

    # Required cosine similarity.
    w1, w2 = "ကျောင်းသား", "ကျောင်းသူ"
    print("=== Cosine similarity (required) ===")
    v1 = np.asarray(model.get_word_vector(normalize_my(w1) if args.normalize_myanmar else w1), dtype=np.float32)
    v2 = np.asarray(model.get_word_vector(normalize_my(w2) if args.normalize_myanmar else w2), dtype=np.float32)
    sim = cosine_similarity(v1, v2)

    in1 = model.has_word(normalize_my(w1) if args.normalize_myanmar else w1)
    in2 = model.has_word(normalize_my(w2) if args.normalize_myanmar else w2)
    print(f"Word 1: {w1!r} | in_vocab={in1} | shape={v1.shape} | L2 norm={l2_norm(v1):.6f}")
    print(f"Word 2: {w2!r} | in_vocab={in2} | shape={v2.shape} | L2 norm={l2_norm(v2):.6f}")
    print(f"Cosine similarity({w1!r}, {w2!r}) = {sim:.6f}")
    print()
    print("Note: For a .bin FastText model, OOV words still receive a subword-composed vector.")
    print("For a .vec model, OOV words cannot be composed and are treated as missing.")


if __name__ == "__main__":
    main()
