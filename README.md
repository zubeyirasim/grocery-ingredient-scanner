<div align="center">

# Hybrid Grocery Ingredient & Additive Scanner

**Vision LLM OCR + Deterministic Position-Weighted Rule Engine for Packaged Food Analysis**

[![Live App](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://grocery-ingredient-scanner-physy9duy88uwkyjyf2khf.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Gemini API](https://img.shields.io/badge/OCR-Google%20Gemini%20Flash-4285F4?style=for-the-badge&logo=google&logoColor=white)](https://ai.google.dev/)
[![RapidFuzz](https://img.shields.io/badge/Matching-RapidFuzz-00A86B?style=for-the-badge)](https://github.com/rapidfuzz/RapidFuzz)

</div>

---

## Overview

Reading ingredient labels on packaged food is slow, error-prone, and full of hidden aliases (e.g., E-codes, nested vegetable oils, or misspelled additives). **Hybrid Grocery Ingredient & Additive Scanner** takes a real-world photo of a product's ingredient list and outputs a transparent, explainable health risk score in seconds.

### Why a Hybrid Architecture?

| Approach | Limitation | How This Project Solves It |
| :--- | :--- | :--- |
| **Traditional OCR** (e.g., Tesseract) | Fails on glossy, curved, wrinkled, or low-light packaging. | Delegates raw transcription to a **Vision LLM** (Gemini Flash). |
| **End-to-End LLM Scoring** | Probabilistic black box; can hallucinate risks or give inconsistent scores. | Delegates parsing, matching, and scoring to a **100% deterministic Python engine**. |

---

## System Architecture

```mermaid
flowchart LR
    A["Packaging Photo<br/>(JPG / PNG / HEIC)"] --> B["Image Preprocessing<br/>(EXIF Fix & 1280px Resize)"]
    B --> C["Resilient Vision OCR<br/>(6-Model Gemini Fallback)"]
    C --> D["Structure-Aware Parser<br/>(Nested Parentheses & TR Decimals)"]
    D --> E["Deterministic Rule Engine<br/>(RapidFuzz >= 84% & 42 TR/EN Rules)"]
    E --> F["Explainable Score<br/>(Position-Weighted Breakdown)"]
```

### Core Pipeline Details

1. **Mobile-Ready Preprocessing:** Fixes mobile EXIF rotation issues, supports HEIC/standard formats, and resizes images to `1280px` max width via Pillow for low-latency inference.
2. **Resilient Vision OCR:** Routes transcription through a **6-model Google Gemini Flash auto-fallback chain** with a `15s` timeout guard per model to handle transient errors and rate limits.
3. **Structure-Aware Parsing:** Splits top-level ingredients while preserving nested sub-ingredients (e.g., `Vegetable Oil (Palm, Sunflower)`) and Turkish decimal notation (`%7,3`).
4. **Fuzzy Matching & Context Guards:** Matches extracted tokens against a curated **42-item bilingual (TR/EN)** additive & E-code database (`additives.json`) using `RapidFuzz` (threshold `>= 84%`), E-code normalization (`E 250` → `e250`), safe-ingredient whitelists (`ascorbic acid` ≠ `sorbic acid`), negation checks (`şeker ilavesiz`, `doğal aroma`), and a **zero-penalty Info tier** for benign industrial additives.
5. **Position-Weighted Scoring (XAI):** Since food labels list ingredients in descending order by weight, additives found in ranks **1–3** carry a **1.5x** penalty multiplier, and ranks **4–6** carry **1.2x**. Every point deduction is shown explicitly to the user.

---

## Engineering Iterations & Error Analysis

| Version | Problem Discovered | Engineering Fix | Measured Impact |
| :--- | :--- | :--- | :--- |
| **v1 → v2** | A hazelnut spread scored `92/100` because `Palm` inside parentheses and rank-1 `Sugar` were missed. | Built parenthesis-aware rank tracking, expanded additive database, and added position multipliers. | Score corrected to `48/100` (High Risk). |
| **v2.0 → v2.1** | 2 False Positives in testing: `ascorbic acid` (Vitamin C) fuzzy-matched `sorbic acid` (91%), and `natural flavor` triggered `artificial flavor`. | Introduced `SAFE_EXACT_TOKENS` whitelist and natural vs. nature-identical flavor filtering. | Precision increased from `94.4%` to `100.0%`. |
| **v2.1 → v2.2** | Needed bilingual TR/EN support, mobile photo compatibility, and transparency for harmless additives. | Unified 42-item TR/EN JSON schema, added zero-penalty Info tier, EXIF/HEIC support, and 6-model fallback chain. | Deployed live on Streamlit Cloud. |

---

## Evaluation Benchmarks

Evaluated with an automated script (`evaluate.py`) against both controlled text cases and real-world smartphone photos:

| Benchmark | Products | TP / FP / FN | Precision | Recall | F1-Score | Fuzzy Rescues | Avg. Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Controlled Text Set (v2.1)** | 12 | 34 / 0 / 0 | **100.0%** | **100.0%** | **100.0%** | 4 items | `< 0.1s` (Offline) |
| **Real Packaging Photos (End-to-End)** | 5 | 21 / 0 / 0 | **100.0%** | **100.0%** | **100.0%** | 2 items | `3.79s` / image |

> Real-world fuzzy rescues caught manufacturer typos and OCR artifacts such as `Karragenan` (94% match) and `Glukoz Şurubu` (92% match).

---

## Getting Started (Local Setup)

### 1. Clone the repository
```bash
git clone [https://github.com/zubeyirasim/grocery-ingredient-scanner.git](https://github.com/zubeyirasim/grocery-ingredient-scanner.git)
cd grocery-ingredient-scanner
```

### 2. Create a virtual environment & install dependencies
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure your API key
Copy `.env.example` to `.env` and add your Google Gemini API key:
```env
GEMINI_API_KEY="your_api_key_here"
```

### 4. Run the app (or the evaluation suite)
```bash
# Launch the Streamlit web app
streamlit run app.py

# Run automated Precision / Recall / F1 benchmarks
python evaluate.py
```

---

## Repository Structure

```text
grocery-ingredient-scanner/
├── app.py                # Streamlit UI, EXIF/HEIC preprocessing & 6-model Gemini fallback
├── analyser.py           # Structure-aware parser, RapidFuzz engine & position-weighted scorer
├── additives.json        # 42-item bilingual (TR/EN) additive & E-code knowledge base
├── evaluate.py           # Automated benchmark runner (Precision / Recall / F1)
├── test_dataset.json     # 12-product controlled text benchmark
├── image_dataset.json    # 5-product real packaging photo benchmark
├── eval_results.csv      # Text benchmark output logs
├── eval_images.csv       # End-to-end photo benchmark output logs
├── test_images/          # Sample real-world packaging photos
├── requirements.txt      # Python dependencies
├── .env.example          # Environment variable template
└── .gitignore            # Git exclusions
```

---

## Known Limitations & Future Roadmap

During live testing, relying solely on a single free-tier API provider proved to be a single point of failure when all fallback models experience simultaneous `503` congestion. Planned architectural upgrades:

- [ ] **Barcode Lookup & Local Cache:** Query OpenFoodFacts / local cache by barcode first for instant, zero-API-cost results on known products.
- [ ] **Multi-Provider Fallback:** Route OCR requests to an alternative provider (e.g., Groq / OpenRouter) if Google AI Studio endpoints return `503`/`429`.
- [ ] **Offline OCR Fallback:** Integrate a lightweight local OCR engine (e.g., PaddleOCR or small open-weight VLM) to eliminate external API dependency.
- [ ] **Expanded Benchmark & Nutrition Facts:** Scale evaluation beyond 17 products and incorporate macronutrient / Nutri-Score alignment.

---

## Author

**Zübeyir Asım Akbaşoğlu**  
Artificial Intelligence Engineering — Beykoz University  
*Developed for the Introduction to Artificial Intelligence course (Fall 2026).*