# GloVe & Myanmar FastText Embedding Explorer

A compact, hands-on project for exploring **pretrained word embeddings** — Stanford's English **GloVe 50d** vectors and **Facebook's Myanmar (Burmese) FastText** vectors — using Python and NumPy.

It was built as part of an NLP assignment on pretrained word vectors, with practical attention to **Unicode / Myanmar script handling**, **out-of-vocabulary (OOV)** behavior, and **cosine similarity**.

---

## ✨ What's Inside

| File | Description |
| --- | --- |
| `explore_glove.py` | Loads `glove.6B.50d.txt` into a `dict[str, np.ndarray]` (`float32`, shape `(50,)`), validates token counts, prints counts/norms/vectors for `cat`, `king`, `school`, and shows a few cosine similarities. |
| `explore_fasttext_my.py` | Loads a Myanmar FastText model (`.bin` via `fasttext`, or `.vec`/`.vec.gz` via a NumPy-only reader, or downloads from Hugging Face), prints dimension/vocab size, inspects 5 Burmese words, and computes cosine similarity between `ကျောင်းသား` and `ကျောင်းသူ`. Includes UTF-8 / NFC / Zawgyi / OOV notes. |
| `.gitignore` | Keeps large embedding files and archives out of Git. |

---

## 📁 Project Structure

```text
.
├── explore_glove.py          # English GloVe 50d explorer (NumPy)
├── explore_fasttext_my.py    # Myanmar FastText explorer (NumPy + fasttext)
├── .gitignore
├── README.md
└── data/
    └── glove/
        ├── glove.6B.zip          # downloaded archive (not tracked)
        └── glove.6B.50d.txt      # extracted 50d vectors (not tracked)
```

Large model/vector files are **not committed** to the repository — download them locally using the steps below.

---

## 🚀 Quick Start

### 1. Requirements

- Python 3.10+
- `numpy` (required for both scripts)
- `huggingface_hub` (required for automatic Hugging Face download)
- `fasttext` (required for `.bin` models with subword/OOV support)
- Optional: `myanmartools` + `pyicu` (Zawgyi detection/conversion)

```powershell
pip install numpy huggingface_hub fasttext
# optional, for Zawgyi auto-detection:
pip install myanmartools pyicu
```

> **Note:** `fasttext` sometimes needs a C++ build toolchain on Windows. If installation is problematic, you can still run `explore_fasttext_my.py` against a `.vec` / `.vec.gz` text file with just NumPy.

### 2. Download GloVe 50d

GloVe vectors are released under the **Public Domain Dedication and License** (Stanford NLP).

```bash
mkdir -p data/glove
curl -L -o data/glove/glove.6B.zip https://nlp.stanford.edu/data/glove.6B.zip
unzip -j data/glove/glove.6B.zip glove.6B.50d.txt -d data/glove/
```

If Stanford's direct download is slow or times out, download `glove.6B.zip` from the [stanfordnlp/glove Hugging Face mirror](https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip) and extract `glove.6B.50d.txt` into `data/glove/`.

On Windows (PowerShell), the equivalent is:

```powershell
New-Item -ItemType Directory -Force -Path data\glove | Out-Null
curl.exe -L -o data\glove\glove.6B.zip https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip
tar -xf data\glove\glove.6B.zip -C data\glove glove.6B.50d.txt
```

### 3. Run the GloVe explorer

```powershell
python explore_glove.py
```

Expected output includes:

```text
Loading GloVe embeddings from: data\glove\glove.6B.50d.txt
Total loaded word vectors: 400000

Word: 'cat'
  Shape: (50,)
  L2 norm: 4.407863
  Vector (rounded to 4 dp): [ 0.4528, -0.5011, ... ]
...
```

### 4. Run the Myanmar FastText explorer

**Option A — download from Hugging Face** (`facebook/fasttext-my-vectors`, file `model.bin`):

```powershell
python explore_fasttext_my.py --hf-repo facebook/fasttext-my-vectors --hf-filename model.bin
```

**Option B — local `.bin` model** (recommended; supports subword vectors for OOV words):

```powershell
python explore_fasttext_my.py --model-path path\to\cc.my.300.bin
```

**Option C — local `.vec` / `.vec.gz` text vectors:**

```powershell
python explore_fasttext_my.py --model-path path\to\cc.my.300.vec.gz
```

Useful flags:

```powershell
python explore_fasttext_my.py --model-path path\to\model.bin --full-vector
python explore_fasttext_my.py --model-path path\to\model.bin --preview 10 --normalize-myanmar
```

---

## 🔍 How It Works

### GloVe (`explore_glove.py`)

- Reads `data/glove/glove.6B.50d.txt` line by line.
- Each valid line has exactly **51 tokens**: `word` + 50 floats. Malformed lines are skipped.
- Vectors are stored as `np.float32` arrays of shape `(50,)` in a Python dictionary keyed by lowercase words (`glove.6B` is uncased).
- Prints the total number of loaded vectors, then for `cat`, `king`, and `school` prints:
  - vector shape,
  - L2 norm (`np.linalg.norm`),
  - the full 50-d vector rounded to 4 decimal places.
- Handles OOV words gracefully (prints an OOV message rather than crashing).
- Bonus: shows cosine similarity between sample word pairs as a sanity check.

### Myanmar FastText (`explore_fasttext_my.py`)

- Loads a pretrained Myanmar model from:
  - a local `.bin` file using the `fasttext` Python package,
  - a local `.vec` / `.vec.gz` using a NumPy-only reader (UTF-8 BOM-tolerant),
  - or Hugging Face Hub via `huggingface_hub.hf_hub_download`.
- Reports the embedding dimension / vector shape `(dim,)`, vocabulary size, and model format.
- Inspects 5 Myanmar Unicode words: `မြန်မာ`, `ဘာသာ`, `စာ`, `ကျောင်း`, `ကွန်ပျူတာ` — printing shape, L2 norm, and vector values rounded to 4 dp (preview or full vector).
- Implements a safe cosine similarity function:

  ```python
  def cosine_similarity(a, b):
      na, nb = np.linalg.norm(a), np.linalg.norm(b)
      if na == 0.0 or nb == 0.0:
          return 0.0
      return float(np.dot(a, b) / (na * nb))
  ```

- Computes cosine similarity between **`ကျောင်းသား`** ("student", male) and **`ကျောင်းသူ`** ("student", female), and reports whether each word is in the trained vocabulary.

---

## 🧠 Key Concepts & Gotchas

### UTF-8 and Myanmar Unicode Normalization

- Always handle Myanmar text as **UTF-8** (e.g. `encoding="utf-8"` in Python) and save source files as UTF-8.
- Myanmar script includes combining marks and multiple codepoint sequences that can look identical. Apply **Unicode NFC normalization** (`unicodedata.normalize("NFC", text)`) before lookup so equivalent strings map to the same key.
- Myanmar has no upper/lower case, so casefolding is not relevant (unlike GloVe's uncased English vocabulary).

### Zawgyi vs Unicode

- **Zawgyi** is a legacy, non-Unicode encoding for Burmese that reuses code points in incompatible ways. The same visual word can be different characters/bytes in Zawgyi and Unicode.
- Looking up Zawgyi text in a Unicode-trained model causes **false OOVs or wrong vectors**.
- If inputs may be Zawgyi, detect and convert **Zawgyi → Unicode** before normalization/lookup (e.g. `myanmartools` + ICU/pyicu transliterator). Pass `--normalize-myanmar` to enable optional detection when those packages are installed.

### Out-of-Vocabulary (OOV) and Subword Behavior

| Model format | OOV handling |
| --- | --- |
| FastText `.bin` | Supports **character n-gram subwords**, so even unseen words get a composed vector — very useful for Myanmar's morphology and spelling variation. The scripts still report exact in-vocab status. |
| FastText `.vec` / `.vec.gz` | Plain word → vector table with **no subword synthesis**. OOV words are reported as missing and represented as a zero vector by the loader. |
| GloVe `.txt` | Plain word → vector table. OOV words are reported gracefully as not found. |

---

## 🛠 Troubleshooting

| Issue | Fix |
| --- | --- |
| `Error: embeddings file not found: data\glove\glove.6B.50d.txt` | Download GloVe 50d into `data/glove/` (see Quick Start). |
| `No module named 'fasttext'` | `pip install fasttext`, or use a `.vec` file (NumPy-only). |
| `No module named 'huggingface_hub'` | `pip install huggingface_hub`, or pass `--model-path` for a local model. |
| `pip install fasttext` fails on Windows | Install a C++ compiler / use a prebuilt wheel (e.g. `fasttext-wheel`) or use a `.vec` file. |
| Myanmar words show as OOV | Check UTF-8 decoding, NFC normalization, and whether the text is Zawgyi-encoded. For `.bin` models, subwords should still provide a vector. |
| Cosine similarity is `0.000000` | One of the vectors has zero norm (common for OOV in `.vec` models); cosine is undefined for zero vectors and the function returns `0.0` safely. |

---

## 📄 Data Sources & License

- **GloVe**: Stanford NLP — [GloVe: Global Vectors for Word Representation](https://nlp.stanford.edu/projects/glove/). Public Domain Dedication and License (CC0 1.0).
- **Myanmar FastText**: [facebook/fasttext-my-vectors](https://huggingface.co/facebook/fasttext-my-vectors) on Hugging Face (FastText / Facebook AI Research).

---

## ✅ Summary

This project demonstrates how to load, inspect, and compare pretrained word embeddings across two very different languages and formats — English GloVe (fixed 50-d word table) and Burmese FastText (subword-aware vectors with Unicode/Zawgyi considerations) — using clean, dependency-light Python + NumPy code.
