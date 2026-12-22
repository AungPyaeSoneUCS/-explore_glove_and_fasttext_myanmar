<p align="center">
  <a href="../README.md"><img src="../assets/heading.svg" alt="GloVe &amp; Myanmar FastText Embedding Explorer" width="100%"></a>
</p>

<p align="center">
  <a href="../README.md">← Main README</a> ·
  <a href="../explore_glove.py">Source: explore_glove.py</a> ·
  <a href="explore_fasttext_my.md">Sibling module: Myanmar FastText →</a>
</p>

---

# 📘 `explore_glove.py` — English GloVe 50d Explorer

Loads Stanford's pretrained **GloVe 50d** word vectors into a Python dictionary of **NumPy `float32` arrays** and inspects selected words.

---

## 📁 Project Structure for This Code

```text
AssignmentII/
├── README.md                  # Main project README (animated heading)
├── assets/heading.svg         # Animated SVG banner
├── docs/
│   └── explore_glove.md       # 👈 This README
├── explore_glove.py           # 🐍 This code file
└── data/
    └── glove/
        ├── glove.6B.zip       # Downloaded archive (untracked)
        └── glove.6B.50d.txt   # Input file (untracked, 400,001 lines)
```

### Internal structure of `explore_glove.py`

```text
explore_glove.py
├── Constants
│   ├── GLOVE_PATH = "data/glove/glove.6B.50d.txt"
│   └── EXPECTED_DIM = 50
├── load_glove(path, dim=50) -> dict[str, np.ndarray]
│   ├── open(..., encoding="utf-8")
│   ├── split(" ") → check len(parts) == dim + 1 (== 51)
│   ├── np.asarray(parts[1:], dtype=np.float32)
│   └── skip malformed lines (wrong token count / non-float / wrong shape)
├── describe_vector(word, embeddings)
│   ├── embeddings.get(word) → OOV message if None
│   ├── np.linalg.norm(vec)        # L2 norm
│   └── np.round(vec, 4) + np.array2string(...)  # full 50-d vector
└── main()
    ├── optional sys.argv[1] path override
    ├── load_glove() + print total vector count
    ├── loop over ["cat", "king", "school"]
    └── cosine sanity check: (king, queen), (cat, dog), (cat, school)
```

---

## ⚙️ Requirements

- Python 3.10+
- `numpy` only (no other third-party packages)

```powershell
pip install numpy
```

---

## ⬇️ Data Setup

GloVe is released under the **Public Domain Dedication and License (CC0 1.0)**.

**Bash:**

```bash
mkdir -p data/glove
curl -L -o data/glove/glove.6B.zip https://nlp.stanford.edu/data/glove.6B.zip
unzip -j data/glove/glove.6B.zip glove.6B.50d.txt -d data/glove/
```

**PowerShell (Hugging Face mirror):**

```powershell
New-Item -ItemType Directory -Force -Path data\glove | Out-Null
curl.exe -L -o data\glove\glove.6B.zip https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip
tar -xf data\glove\glove.6B.zip -C data\glove glove.6B.50d.txt
```

Each valid line must contain **51 tokens**: `word` + 50 floats. `glove.6B` is **uncased**, so lookups are lowercase.

---

## ▶️ Usage

```powershell
# Default path: data/glove/glove.6B.50d.txt
python explore_glove.py

# Custom path
python explore_glove.py path\to\glove.6B.50d.txt
```

### Example output (excerpt)

```text
Loading GloVe embeddings from: data\glove\glove.6B.50d.txt
Total loaded word vectors: 400001

Word: 'cat'
  Shape: (50,)
  L2 norm: 4.407863
  Vector (rounded to 4 dp): [ 0.4528, -0.5011, -0.5371, -0.0157,  0.2219,  0.5460, -0.6730, -0.6891,
  0.6349, -0.1973, ...  0.7128,  0.2378]

Word: 'king'
  Shape: (50,)
  L2 norm: 5.374482
  Vector (rounded to 4 dp): [ 0.5045,  0.6861, -0.5952, ... -0.6443, -0.5104]

Word: 'school'
  Shape: (50,)
  L2 norm: 5.829602
  Vector (rounded to 4 dp): [-0.9063,  1.2485, -0.7969, ... -0.1874,  0.6281]

Cosine similarities (sanity check):
```

---

## 🔎 Function Reference

| Function | Behavior |
| --- | --- |
| `load_glove(path, dim=50)` | Streams the text file line by line, skips malformed lines (`len(parts) != 51`, non-float values, wrong shape), returns `dict[str, np.ndarray]` with `float32` vectors of shape `(50,)`. Prints a warning if any lines were skipped. |
| `describe_vector(word, embeddings)` | Prints `Shape`, `L2 norm`, and the full 50-d vector rounded to 4 decimal places; prints an OOV message if the word is missing instead of raising an error. |
| `main()` | Loads the file (path from `sys.argv[1]` or default), prints total vector count, inspects `cat`, `king`, `school`, and prints cosine similarity for a few sanity-check pairs. |

---

## ✅ Requirements Checklist

1. ✅ NumPy dictionary `word -> float32` array of shape `(50,)`
2. ✅ Skips lines whose token count isn't `51` (word + 50 floats)
3. ✅ Prints total loaded word vectors (`400001` for `glove.6B.50d.txt`)
4. ✅ Looks up `"cat"`, `"king"`, `"school"` (lowercased, uncased vocab)
5. ✅ Prints shape, L2 norm, full 50-d vector rounded to 4 dp; handles OOV gracefully

---

## 🛠 Troubleshooting

| Issue | Fix |
| --- | --- |
| `Error: embeddings file not found` | Download `glove.6B.50d.txt` into `data/glove/` or pass a custom path as `sys.argv[1]`. |
| `Skipped N malformed line(s)` | Expected for edited/corrupted files; the original Stanford file has zero malformed lines. |
| OOV word | GloVe has a fixed vocabulary; check spelling/case (must be lowercase English). |

---

<p align="center">
  <a href="../README.md">← Back to Main README</a> ·
  <a href="../explore_glove.py">Open explore_glove.py</a> ·
  <a href="explore_fasttext_my.md">Next: Myanmar FastText README →</a>
</p>
