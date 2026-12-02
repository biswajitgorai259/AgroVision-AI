# AgroVision AI — Smart Agriculture Plant Disease Detection & Leaf Analysis

A complete, 100% Python web application built with **Streamlit**, **OpenCV**, **TensorFlow/Keras**, **NumPy**, **Pandas**, **PostgreSQL (SQLAlchemy + psycopg)**, **Plotly**, and **Google Gemini API** for plant leaf disease detection, strict leaf validation, and agronomic decision support using the **PlantVillage** dataset.

---

## Project Structure

```text
.
├── app.py                          # Main Streamlit web application entry point
├── config.py                       # Configuration, DATABASE_URL normalizer & .env loader
├── train.py                        # TensorFlow/Keras MobileNetV2 PlantVillage CNN training script
├── train_leaf_validator.py         # Binary Plant-Leaf vs Non-Plant-Leaf CNN training script
├── requirements.txt                # Production Python dependencies for Render & local deployment
├── render.yaml                     # Render Web Service + PostgreSQL Blueprint
├── .python-version                 # Pins Python 3.11.9 for Render builds
├── .env.example                    # Environment variable template (GEMINI_API_KEY, DATABASE_URL)
├── .gitignore                      # Excludes .env, local datasets, caches & temporary files
├── .streamlit/
│   └── config.toml                 # Streamlit theme & reverse-proxy upload configuration
├── modules/
│   ├── __init__.py
│   ├── ai_advisor.py               # Gemini AI agronomic guidance & multi-turn agronomy chat
│   ├── database.py                 # PostgreSQL CRUD, analytics & CSV export via SQLAlchemy + psycopg
│   ├── disease_catalog.py          # 38-class PlantVillage pathology reference
│   ├── image_processing.py         # OpenCV denoising, HSV segmentation & feature extraction
│   ├── leaf_validator.py           # Strict multi-stage plant leaf gate & species verifier
│   ├── model_service.py            # Cached TensorFlow/Keras CNN loader & inference engine
│   ├── pages.py                    # Streamlit pages (Dashboard, Detection, CV Lab, Encyclopedia, Chat, Analytics, About)
│   └── styles.py                   # Green & white Light Mode + dark botanical Dark Mode CSS theme
├── models/
│   ├── leaf_validator_model.keras  # Trained binary Plant Leaf vs Non-Plant Leaf CNN
│   ├── leaf_validator_metrics.json # Validator evaluation metrics
│   ├── plant_disease_model.keras   # Trained 38-class PlantVillage Keras CNN model
│   ├── class_indices.json          # Ordered PlantVillage class labels
│   └── training_metrics.json       # Real training/validation accuracy & loss curves
├── scripts/
│   ├── download_plantvillage.py    # Utility to download PlantVillage dataset locally
│   └── start_app.py                # Resilient Streamlit startup launcher
├── tests/
│   ├── verify_app.py               # Core unit & integration verification tests
│   └── test_leaf_validation.py     # Strict leaf validation & rejection gate tests
└── data/
    ├── samples/                    # Real PlantVillage test leaf samples
    ├── uploads/                    # Saved prediction thumbnails (runtime, ignored by git)
    └── plantvillage/               # Local PlantVillage training dataset (ignored by git)
```

---

## Local Quick Start

### 1. Create a Virtual Environment & Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure Environment Variables (`.env`)
Copy `.env.example` to `.env` and add your Gemini API key:
```bash
cp .env.example .env
```
Edit `.env`:
```env
GEMINI_API_KEY="your_actual_gemini_api_key"
GEMINI_MODEL="gemini-4-hydrogen"
```
> **Security Note:** `.env` is listed in `.gitignore` and is never committed to GitHub or exposed in the UI. If no key is provided, the app gracefully falls back to the built-in PlantVillage scientific catalog.

### 3. Run the Streamlit Website Locally
```bash
streamlit run app.py
```

---

## Deploying to Render (Public Web Service)

### Architecture & Render Compatibility Notes
- **Pretrained Models Included:** `models/plant_disease_model.keras` (~13 MB) and `models/leaf_validator_model.keras` (~11 MB) are lightweight MobileNetV2 Keras models checked directly into `models/`. The app **never** downloads or trains datasets on startup.
- **Model Caching:** Models are cached once per process using `@st.cache_resource` and lazy-loaded on first diagnosis, keeping startup fast and memory usage bounded.
- **Recommended Render Instance Type:** Because TensorFlow + OpenCV + Streamlit require ~600–800 MB RAM at inference time, use at least the **Render Starter** (or **Standard — 2 GB RAM** recommended in `render.yaml`) plan rather than the 512 MB Free tier to avoid out-of-memory kills during CNN inference.
- **PostgreSQL Persistence (`DATABASE_URL`):** Prediction records are stored in **Render PostgreSQL** using **SQLAlchemy 2.0** and **psycopg3**. Tables (`predictions`) and indexes are created automatically on startup (`Base.metadata.create_all`).
- **Light & Dark Mode:** Switch seamlessly from the sidebar toggle; selection persists across all pages and reruns.

### Exact Render Configuration
- **Runtime / Environment:** Python 3 (`3.11.9` pinned via `.python-version` and `render.yaml`)
- **Build Command:**
  ```bash
  pip install --upgrade pip && pip install -r requirements.txt
  ```
- **Start Command:**
  ```bash
  streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true
  ```
- **Health Check Path:** `/_stcore/health`

### Required & Optional Environment Variables (Set in Render Dashboard -> Environment)
| Variable | Required | Default / Example | Purpose |
| --- | --- | --- | --- |
| `DATABASE_URL` | Yes | *(injected by Render PostgreSQL)* | PostgreSQL connection string (`postgres://` or `postgresql://`) |
| `GEMINI_API_KEY` | Recommended | *(secret from Google AI Studio)* | Enables Gemini agronomic guidance & multi-turn Agronomy Chat |
| `GEMINI_MODEL` | Optional | `gemini-4-hydrogen` | Overrides the default Gemini text model |
| `TF_ENABLE_ONEDNN_OPTS` | Recommended | `0` | Disables noisy TensorFlow oneDNN logs |
| `TF_CPP_MIN_LOG_LEVEL` | Recommended | `3` | Suppresses TensorFlow C++ info warnings |
| `OMP_NUM_THREADS` | Recommended | `2` | Caps OpenMP threads to keep container RAM predictable |
| `AGROVISION_DATA_DIR` | Optional (if disk mounted) | `/var/data` | Stores uploaded leaf thumbnails persistently |

### GitHub Preparation Checklist
Before pushing to GitHub:
1. Confirm `.env`, `*.db`, `data/uploads/`, and `data/plantvillage/` are **excluded** (already configured in `.gitignore`).
2. Confirm `models/*.keras`, `models/*.json`, `data/samples/*.jpg`, `requirements.txt`, `render.yaml`, `.python-version`, `.streamlit/config.toml`, `app.py`, `config.py`, and `modules/` are **tracked**.
3. Initialize and push (only when ready):
   ```bash
   git status
   git add .
   git commit -m "Prepare AgroVision AI Streamlit app for Render deployment"
   git push -u origin main
   ```

### Step-by-Step Render Deployment
1. **Option 1 — Render Blueprint (`render.yaml`):**
   - Log in to [Render Dashboard](https://dashboard.render.com) -> **New +** -> **Blueprint**.
   - Connect your GitHub repository containing this project.
   - Render reads `render.yaml` automatically (Python `3.11.9`, build/start commands, health check, and `/var/data` disk).
   - Enter your `GEMINI_API_KEY` secret when prompted and click **Apply**.
2. **Option 2 — Manual Render Web Service:**
   - Click **New +** -> **Web Service** -> connect your GitHub repo.
   - Set **Runtime** to `Python 3`.
   - Set **Build Command** to `pip install --upgrade pip && pip install -r requirements.txt`.
   - Set **Start Command** to `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`.
   - Add Environment Variables (`GEMINI_API_KEY`, `TF_ENABLE_ONEDNN_OPTS=0`, `TF_CPP_MIN_LOG_LEVEL=3`, `OMP_NUM_THREADS=2`).
   - Optionally attach a Persistent Disk at `/var/data` and set `AGROVISION_DATA_DIR=/var/data`.
   - Click **Create Web Service**.

### Public URL Verification Checklist
Once Render shows **Live**:
1. Check `https://<your-service>.onrender.com/_stcore/health` returns `ok`.
2. Open `https://<your-service>.onrender.com` and verify the green-and-white **AgroVision AI** Dashboard loads with all sidebar pages (`Dashboard`, `Disease Detection`, `Image Processing`, `Disease Information`, `AI Agronomist Chat`, `Analytics`, `About`).
3. On **Disease Detection**, select a PlantVillage sample or upload a real leaf photo and confirm CNN classification + OpenCV lesion masks + PostgreSQL save succeed.
4. Upload a non-leaf photo (e.g., person, car, or screenshot) and confirm the validation gate rejects it immediately with `"Invalid Image! Please upload a clear plant leaf image to detect plant diseases."`.
5. Test **AI Agronomist Chat** or **Generate AI Agronomic Recommendations** to verify `GEMINI_API_KEY` works in production.

---

## PlantVillage Dataset & Model Retraining Instructions

To retrain the models locally from scratch (training requires `scikit-learn` in addition to `requirements.txt`):
```bash
pip install scikit-learn
python scripts/download_plantvillage.py --max-per-class 50
python train_leaf_validator.py --epochs 12
python train.py --source local --epochs 25
```
