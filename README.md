<h1 align="center">
  <img src="assets/heading.svg" alt="GloVe &amp; Myanmar FastText Embedding Explorer" width="100%">
</h1>

<p align="center">
  <strong>A modern, hands-on exploration of pretrained word embeddings — English GloVe 50d &amp; Myanmar FastText</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&amp;logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/NumPy-2.x-4B8BBE?logo=numpy&amp;logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/GloVe-50d-4F46E5" alt="GloVe 50d">
  <img src="https://img.shields.io/badge/FastText-Myanmar-059669" alt="FastText Myanmar">
  <img src="https://img.shields.io/badge/License-MIT%20(free%20for%20use)-22c55e" alt="MIT License - free for use">
</p>

---

## 📑 Table of Contents

- [✨ Overview](#-overview)
- [📁 Project Structure](#-project-structure)
  - [Structure for Each Code File](#structure-for-each-code-file)
- [🚀 Quick Start](#-quick-start)
- [🧩 Code Modules](#-code-modules)
- [📓 Assignment Notebooks](#-assignment-notebooks)
- [🧠 Key Concepts](#-key-concepts)
- [🛠 Troubleshooting](#-troubleshooting)
- [📄 Data Sources & License](#-data-sources--license)

---

## ✨ Overview

This project explores **pretrained word vectors** in two languages and two formats:

| Language | Model | Format | Key Idea |
| --- | --- | --- | --- |
| English | Stanford **GloVe 50d** (400,001 vectors) | Plain `.txt` word → vector table | Fixed 50-dimensional vectors; strict line validation, norms, cosine sanity checks |
| Myanmar (Burmese) | Facebook **FastText Myanmar** | `.bin` (subword-aware) or `.vec` | Character n-gram subwords for OOV words, plus UTF-8 / NFC / Zawgyi handling |

Everything is implemented in clean, dependency-light **Python + NumPy**, with separate deep-dive documentation for each code file.

> 💡 **Tip:** The heading above is an animated SVG banner (`assets/heading.svg`) — gradient-shifting title, floating motion, shimmer underline, and a blinking terminal cursor.

---

## 📁 Project Structure

```text
.
├── README.md                       # 👈 You are here (modern design, animated heading)
├── LICENSE                         # 📜 MIT License (free for use) + third-party notices
├── .gitignore                      # Ignores large embedding files & archives
├── assets/
│   └── heading.svg                 # ✨ Animated SVG heading banner
├── docs/
│   ├── explore_glove.md            # 📘 Dedicated README for explore_glove.py
│   └── explore_fasttext_my.md      # 📘 Dedicated README for explore_fasttext_my.py
├── explore_glove.py                # 🐍 English GloVe 50d explorer
├── explore_fasttext_my.py          # 🐍 Myanmar FastText explorer
├── "Assignment II Dec 12.ipynb"    # 📓 Myanmar FastText + cosine notebook
├── "assignment II.ipynb"           # 📓 pyidaungsu syllable/word segmentation
├── "assignment II re.ipynb"        # 📓 Stanza + pyidaungsu tokenization comparison
├── "assignment 1.ipynb"            # 📓 Myanmar Unicode regex text cleaning
└── data/                           # Local, untracked model files
    └── glove/
        ├── glove.6B.zip            # Downloaded archive (not in Git)
        └── glove.6B.50d.txt        # Extracted 50d vectors (not in Git)
```

### Structure for Each Code File

#### 1. [`explore_glove.py`](explore_glove.py) → [`docs/explore_glove.md`](docs/explore_glove.md)

```text
explore_glove.py
├── GLOVE_PATH / EXPECTED_DIM = 50       # Default data path & vector dimension
├── load_glove(path, dim=50)             # Reads .txt → dict[str, np.ndarray] float32
│   ├── token-count check (== 51)        # Skips malformed lines
│   └── np.asarray(..., dtype=np.float32)
├── describe_vector(word, embeddings)    # Shape, L2 norm, full 50-d vector (4 dp)
│   └── OOV guard (graceful message)
└── main()                               # Total count + cat / king / school + cosine pairs
```

#### 2. [`explore_fasttext_my.py`](explore_fasttext_my.py) → [`docs/explore_fasttext_my.md`](docs/explore_fasttext_my.md)

```text
explore_fasttext_my.py
├── normalize_my(text, use_myanmartools) # UTF-8 text, NFC, optional Zawgyi → Unicode
├── l2_norm(vec)                         # np.linalg.norm
├── cosine_similarity(a, b)              # Safe zero-norm handling (returns 0.0)
├── format_vector(vec, decimals, preview)# 4-dp preview or full vector
├── FastTextVecModel                     # NumPy .vec/.vec.gz reader (no subwords)
├── FastTextBinModel                     # fasttext .bin wrapper (subword/OOV support)
├── load_model(...)                      # Local path OR huggingface_hub download
├── print_notes()                        # UTF-8 / NFC / Zawgyi / OOV guidance
├── describe_word(model, word, ...)      # Shape, L2 norm, vector, vocab status
└── main()                               # CLI, model info, 5 words, required cosine pair
```

---

## 🚀 Quick Start

### 1. Install dependencies

```powershell
pip install numpy huggingface_hub fasttext
# optional, for Zawgyi auto-detection / conversion:
pip install myanmartools pyicu
```

> **Windows note:** `fasttext` may require a C++ build toolchain. If installation fails, you can still run the Myanmar script against a `.vec` / `.vec.gz` file with **NumPy only**.

### 2. Download GloVe 50d (Public Domain / CC0)

**Linux / macOS (Bash):**

```bash
mkdir -p data/glove
curl -L -o data/glove/glove.6B.zip https://nlp.stanford.edu/data/glove.6B.zip
unzip -j data/glove/glove.6B.zip glove.6B.50d.txt -d data/glove/
```

**Windows (PowerShell, using the Hugging Face mirror if Stanford is slow):**

```powershell
New-Item -ItemType Directory -Force -Path data\glove | Out-Null
curl.exe -L -o data\glove\glove.6B.zip https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip
tar -xf data\glove\glove.6B.zip -C data\glove glove.6B.50d.txt
```

### 3. Run both explorers

```powershell
python explore_glove.py
python explore_fasttext_my.py --hf-repo facebook/fasttext-my-vectors --hf-filename model.bin
```

Expected GloVe output (excerpt):

```text
Loading GloVe embeddings from: data\glove\glove.6B.50d.txt
Total loaded word vectors: 400001

Word: 'cat'
  Shape: (50,)
  L2 norm: 4.407863
  Vector (rounded to 4 dp): [ 0.4528, -0.5011, ... ]
```

---

## 🧩 Code Modules

<details open>
<summary><strong>🐍 <a href="explore_glove.py">explore_glove.py</a> — English GloVe 50d</strong> · <a href="docs/explore_glove.md">Full README →</a></summary>

- Loads `data/glove/glove.6B.50d.txt` into `dict[str, np.ndarray]` (`float32`, shape `(50,)`).
- Skips any line whose token count is not `51` (word + 50 floats).
- Prints total loaded vectors, then shape, L2 norm, and full 50-d vector (4 dp) for `cat`, `king`, `school`; OOV words handled gracefully.
- Bonus cosine similarity sanity checks (`king`/`queen`, `cat`/`dog`, `cat`/`school`).

```powershell
python explore_glove.py [path/to/glove.6B.50d.txt]
```

</details>

<details open>
<summary><strong>🐍 <a href="explore_fasttext_my.py">explore_fasttext_my.py</a> — Myanmar FastText</strong> · <a href="docs/explore_fasttext_my.md">Full README →</a></summary>

- Loads a Myanmar FastText model from a local **`.bin`** (`fasttext`), local **`.vec`/`.vec.gz`** (NumPy), or **Hugging Face** (`facebook/fasttext-my-vectors`, `model.bin`).
- Prints embedding dimension / vector shape `(dim,)` and vocabulary size.
- Inspects 5 Myanmar Unicode words: `မြန်မာ`, `ဘာသာ`, `စာ`, `ကျောင်း`, `ကွန်ပျူတာ` — shape, L2 norm, 4-dp vector (preview or full).
- Cosine similarity between **`ကျောင်းသား`** and **`ကျောင်းသူ`**, with safe zero-norm handling.

```powershell
python explore_fasttext_my.py --hf-repo facebook/fasttext-my-vectors --hf-filename model.bin
python explore_fasttext_my.py --model-path path\to\cc.my.300.bin --full-vector
python explore_fasttext_my.py --model-path path\to\cc.my.300.vec.gz --preview 10 --normalize-myanmar
```

</details>

---

## 📓 Assignment Notebooks

The repository also includes four Jupyter notebooks from the course assignments (Python 3 kernel), kept alongside the main scripts as reproducible experiments:

| Notebook | What it does |
| --- | --- |
| [`Assignment II Dec 12.ipynb`](Assignment%20II%20Dec%2012.ipynb) | Installs `fasttext`, `huggingface_hub`, `numpy`; downloads `facebook/fasttext-my-vectors` (`model.bin`), prints dimension / vocabulary size, inspects 5 Myanmar words (`ကျောင်း`, `ဆရာ`, `စာအုပ်`, `မြန်မာ`, `ကွန်ပျူတာ`), and computes cosine similarity between `ကျောင်းသား` and `ကျောင်းသူ` with a zero-norm-safe function. |
| [`assignment II.ipynb`](assignment%20II.ipynb) | Uses `pyidaungsu` to perform **syllable** and **word** segmentation on a Myanmar health-ministry paragraph. |
| [`assignment II re.ipynb`](assignment%20II%20re.ipynb) | Downloads Stanza's Burmese (`my`) tokenizer, then compares **Stanza tokens**, **pyidaungsu syllable segmentation**, and **pyidaungsu word segmentation** on the same paragraph. |
| [`assignment 1.ipynb`](assignment%201.ipynb) | Uses Python `re` to clean a mixed Myanmar/ASCII paragraph by keeping only Myanmar Unicode ranges (`\u1000-\u109F`, `\uAA60-\uAA7F`, `\uA9E0-\uA9FF`) and whitespace (removes emails, URLs, passwords, etc.). |

> These notebooks are exploratory versions of the same NLP/Unicode themes covered by the polished scripts — [`explore_fasttext_my.py`](explore_fasttext_my.py) is the reusable, CLI-ready version of the FastText notebook.

---

## 🧠 Key Concepts

### UTF-8, NFC Normalization & Zawgyi

| Topic | Why it matters |
| --- | --- |
| **UTF-8** | Always read/write Myanmar text as UTF-8 (`encoding="utf-8"`); avoid legacy code pages and byte-level handling. |
| **Unicode NFC** | Myanmar uses combining marks; NFC (`unicodedata.normalize("NFC", s)`) collapses equivalent sequences to the same vocabulary key. No casefolding needed (Myanmar has no case). |
| **Zawgyi vs Unicode** | Zawgyi is a legacy non-Unicode Burmese encoding reusing code points incompatibly. Zawgyi input against a Unicode-trained model gives false OOVs/wrong vectors. Detect and convert **Zawgyi → Unicode** before lookup (`myanmartools` + ICU/pyicu; `--normalize-myanmar` enables optional detection). |

### OOV & Subword Behavior

| Format | OOV behavior |
| --- | --- |
| FastText **`.bin`** | Character n-gram **subwords** synthesize vectors for unseen words — great for Myanmar morphology/spelling variation. Exact in-vocab status is still reported. |
| FastText **`.vec`** | Plain word → vector table; **no subwords**. OOV words are marked missing and returned as a zero vector by the loader. |
| GloVe **`.txt`** | Plain table; OOV words are reported gracefully as *not found*. |

---

## 🛠 Troubleshooting

| Symptom | Fix |
| --- | --- |
| `embeddings file not found: data\glove\glove.6B.50d.txt` | Download & extract GloVe 50d into `data/glove/` (see Quick Start). |
| `No module named 'fasttext'` | `pip install fasttext`, or use a `.vec` file (NumPy-only). |
| `fasttext` build fails on Windows | Install C++ build tools / use a prebuilt wheel, or use a `.vec` file. |
| Myanmar words reported OOV | Verify UTF-8, NFC normalization, and Zawgyi vs Unicode encoding. |
| Cosine similarity = `0.000000` | A vector has zero norm (typical for OOV in `.vec`); cosine is undefined and safely returns `0.0`. |

---

## 📄 License & Data Sources

### Project License — MIT (free for use)

This project is released under the **[MIT License](LICENSE)** — **free for use**, including personal, academic, and commercial use, modification, and redistribution, with only a requirement to keep the copyright/license notice. Provided as-is, without warranty.

### Third-Party Data & Model Licenses

Model/vector files are **not bundled** in this repository; their own licenses apply when downloaded:

| Resource | License |
| --- | --- |
| **[Stanford GloVe](https://nlp.stanford.edu/projects/glove/)** (`glove.6B.50d.txt`) · [HF mirror](https://huggingface.co/stanfordnlp/glove) | **Public Domain Dedication and License (CC0 1.0)** — free for any use |
| **[facebook/fasttext-my-vectors](https://huggingface.co/facebook/fasttext-my-vectors)** (`model.bin`) | **CC BY-SA 3.0** (attribution + share-alike) — Facebook AI Research |

See [`LICENSE`](LICENSE) for the full MIT text and third-party notices.

---

<div align="center">
  <sub>Built with Python &amp; NumPy · Animated heading: <code>assets/heading.svg</code> · Per-code docs: <a href="docs/explore_glove.md">GloVe</a> · <a href="docs/explore_fasttext_my.md">Myanmar FastText</a></sub>
</div>
