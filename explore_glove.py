import os
import sys

import numpy as np

GLOVE_PATH = os.path.join("data", "glove", "glove.6B.50d.txt")
EXPECTED_DIM = 50


def load_glove(path: str, dim: int = EXPECTED_DIM) -> dict[str, np.ndarray]:
    """Load GloVe embeddings into a dict mapping word -> float32 vector.

    Skips malformed lines whose token count isn't (dim + 1).
    """
    embeddings: dict[str, np.ndarray] = {}
    expected_tokens = dim + 1
    skipped = 0

    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.rstrip("\n")
            if not line:
                continue
            parts = line.split(" ")
            if len(parts) != expected_tokens:
                skipped += 1
                continue
            word = parts[0]
            try:
                vector = np.asarray(parts[1:], dtype=np.float32)
            except ValueError:
                skipped += 1
                continue
            if vector.shape != (dim,):
                skipped += 1
                continue
            embeddings[word] = vector

    if skipped:
        print(f"Skipped {skipped} malformed line(s).")
    return embeddings


def describe_vector(word: str, embeddings: dict[str, np.ndarray]) -> None:
    """Print shape, L2 norm, and the vector (rounded to 4 decimals) for a word."""
    vec = embeddings.get(word)
    if vec is None:
        print(f"Word: {word!r}")
        print("  Status: OOV (out of vocabulary) - not found in embeddings")
        print()
        return

    l2_norm = float(np.linalg.norm(vec))
    rounded = np.round(vec, 4)

    print(f"Word: {word!r}")
    print(f"  Shape: {vec.shape}")
    print(f"  L2 norm: {l2_norm:.6f}")
    # Print the full 50-d vector rounded to 4 decimal places.
    # np.array2string gives a clean, readable representation.
    print(f"  Vector (rounded to 4 dp): {np.array2string(rounded, precision=4, separator=', ', floatmode='fixed')}")
    print()


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else GLOVE_PATH
    if not os.path.exists(path):
        print(f"Error: embeddings file not found: {path}")
        print("Expected location: data/glove/glove.6B.50d.txt")
        sys.exit(1)

    print(f"Loading GloVe embeddings from: {path}")
    embeddings = load_glove(path, dim=EXPECTED_DIM)
    print(f"Total loaded word vectors: {len(embeddings)}")
    print()

    # Look up requested words (glove.6B is uncased, so use lowercased forms).
    for word in ["cat", "king", "school"]:
        describe_vector(word.lower(), embeddings)


if __name__ == "__main__":
    main()
