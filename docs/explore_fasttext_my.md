<p align="center">
  <a href="../README.md"><img src="../assets/heading.svg" alt="GloVe &amp; Myanmar FastText Embedding Explorer" width="100%"></a>
</p>

<p align="center">
  <a href="../README.md">← Main README</a> ·
  <a href="../explore_fasttext_my.py">Source: explore_fasttext_my.py</a> ·
  <a href="explore_glove.md">Sibling module: GloVe 50d →</a>
</p>

---

# 📘 `explore_fasttext_my.py` — Myanmar (Burmese) FastText Explorer

Loads pretrained **Myanmar FastText embeddings**, reports model dimension/vocabulary size, inspects 5 Burmese Unicode words, and computes cosine similarity between **`ကျောင်းသား`** and **`ကျောင်းသူ`** — with practical UTF-8 / NFC / Zawgyi and OOV guidance.

---

## 📁 Project Structure for This Code

```text
AssignmentII/
├── README.md                        # Main project README (animated heading)
├── assets/heading.svg               # Animated SVG banner
├── docs/
│   └── explore_fasttext_my.md       # 👈 This README
├── explore_fasttext_my.py           # 🐍 This code file
└── (local model files, untracked)
    ├── model.bin                    # FastText .bin (HF cache or local)
    └── cc.my.300.vec.gz             # Optional .vec text vectors
```

### Internal structure of `explore_fasttext_my.py`

```text
explore_fasttext_my.py
├── Unicode / vector utilities
│   ├── normalize_my(text, use_myanmartools)  # strip + optional Zawgyi→Unicode + NFC
│   ├── l2_norm(vec)                          # np.linalg.norm
│   ├── cosine_similarity(a, b)               # zero-norm safe (returns 0.0)
│   └── format_vector(vec, decimals=4, preview)
├── Model adapters (uniform get_* interface)
│   ├── FastTextVecModel                      # .vec / .vec.gz via NumPy, utf-8-sig
│   │   ├── get_dimension(), get_words(), has_word()
│   │   └── get_word_vector() → zero vector on OOV
│   └── FastTextBinModel                      # .bin via fasttext.load_model
│       ├── get_dimension(), get_words(), has_word()
│       └── get_word_vector() → subword-composed vector even for OOV
├── load_model(model_path, hf_repo, hf_filename, limit)
│   ├── huggingface_hub.hf_hub_download() when no local path
│   └── dispatches .bin → FastTextBinModel, .vec/.txt → FastTextVecModel
├── print_notes()                             # UTF-8 / NFC / Zawgyi / OOV notes
├── describe_word(...)                        # shape, norm, 4-dp vector, vocab status
└── main()                                    # argparse CLI + reports + required cosine
```

---

## ⚙️ Requirements

```powershell
# Core
pip install numpy huggingface_hub fasttext

# Optional (only for Zawgyi detection/conversion)
pip install myanmartools pyicu
```

> **Windows note:** `fasttext` can require a C++ compiler. For a NumPy-only path, use a `.vec` / `.vec.gz` model file with `--model-path`.

---

## ▶️ Usage

### Option A — Download from Hugging Face (default repo)

```powershell
python explore_fasttext_my.py --hf-repo facebook/fasttext-my-vectors --hf-filename model.bin
```

`facebook/fasttext-my-vectors` contains `model.bin`; `huggingface_hub` caches it locally on first run.

### Option B — Local `.bin` model (recommended; subword/OOV support)

```powershell
python explore_fasttext_my.py --model-path path\to\cc.my.300.bin
```

### Option C — Local `.vec` / `.vec.gz` (NumPy-only, no subwords)

```powershell
python explore_fasttext_my.py --model-path path\to\cc.my.300.vec.gz
```

### CLI flags

| Flag | Description |
| --- | --- |
| `--model-path` | Local `.bin` / `.vec` / `.vec.gz` path (or env `FASTTEXT_MY_MODEL`). If omitted, downloads from HF. |
| `--hf-repo` | Hugging Face repo (default `facebook/fasttext-my-vectors`, or env `FASTTEXT_HF_REPO`). |
| `--hf-filename` | File inside HF repo (default `model.bin`, or env `FASTTEXT_HF_FILENAME`). |
| `--limit N` | (`.vec` only) load at most N vectors for a fast smoke test. |
| `--normalize-myanmar` | Apply Unicode NFC normalization and optional Zawgyi detection if `myanmartools` is installed. |
| `--preview N` | Number of vector values to print per word (default `10`). |
| `--full-vector` | Print the entire vector (overrides `--preview`). |

---

## 📤 What It Prints

1. **Notes** — UTF-8, Myanmar Unicode normalization, Zawgyi, and OOV/subword behavior.
2. **Model info** — source path, format (`bin`/`vec`), embedding dimension / vector shape `(dim,)`, vocabulary size.
3. **5 Myanmar Unicode words** — `မြန်မာ`, `ဘာသာ`, `စာ`, `ကျောင်း`, `ကွန်ပျူတာ`, each with in-vocab status, shape, L2 norm, and 4-dp vector (preview or full).
4. **Required cosine similarity** — between `ကျောင်းသား` ("male student") and `ကျောင်းသူ` ("female student"):

```python
def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32).ravel()
    b = np.asarray(b, dtype=np.float32).ravel()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))
```

---

## 🧠 Encoding, Zawgyi & OOV Notes

- **UTF-8:** Read/write Burmese as UTF-8 (`encoding="utf-8"`; the `.vec` reader uses `utf-8-sig` to tolerate a BOM). Keep this source file saved as UTF-8.
- **NFC normalization:** Myanmar has combining marks; `unicodedata.normalize("NFC", text)` ensures equivalent strings share the same vocabulary key. No casefolding (Myanmar has no case).
- **Zawgyi:** A legacy non-Unicode Burmese encoding using overlapping code points incompatibly. Zawgyi input against a Unicode-trained model produces false OOVs or wrong vectors. Detect and convert **Zawgyi → Unicode** before lookup (`myanmartools` + ICU/pyicu; `--normalize-myanmar` enables optional detection when available).
- **OOV / subwords:**
  - `.bin` FastText models synthesize vectors for unseen words via character n-grams (highly useful for Myanmar morphology/spelling variation); exact in-vocab status is still reported.
  - `.vec` files have no subword model; OOV words are marked missing and returned as a zero vector (cosine then safely yields `0.0`).

---

## ✅ Requirements Checklist

1. ✅ Loads model, prints embedding dimension / vector shape and vocabulary size
2. ✅ 5 Myanmar Unicode words: shape, L2 norm, 4-dp vector values (preview or full)
3. ✅ Safe cosine similarity function; computes cosine(`ကျောင်းသား`, `ကျောင်းသူ`)
4. ✅ Brief notes on UTF-8 / NFC / Zawgyi and OOV / subword behavior

---

## 🛠 Troubleshooting

| Issue | Fix |
| --- | --- |
| `Error loading model: ...` | Check `--model-path` or internet access for the HF download; see printed usage hints. |
| `No module named 'fasttext'` | `pip install fasttext`, or use `--model-path ...vec.gz` (NumPy-only). |
| All Myanmar words OOV | Check UTF-8 decoding, NFC normalization, and Zawgyi vs Unicode input. |
| Cosine similarity `0.000000` | Zero-norm vector (OOV in `.vec`); cosine is undefined and safely returns `0.0`. |

---

<p align="center">
  <a href="../README.md">← Back to Main README</a> ·
  <a href="../explore_fasttext_my.py">Open explore_fasttext_my.py</a> ·
  <a href="explore_glove.md">Previous: GloVe 50d README →</a>
</p>
