# RESONANCE — Vibrational Frequency Analyzer
### Full-Stack Setup & Deployment Guide

---

## What You're Getting

| Layer | Tech | What it does |
|---|---|---|
| **Frontend** | HTML + Chart.js | UI, file upload, displays results |
| **Backend** | Python + Flask | Real FFT frequency analysis, YouTube download |
| **Audio Analysis** | librosa + numpy | Actual signal processing (not guessing) |
| **YouTube** | yt-dlp | Downloads audio from any YouTube URL |
| **AI Layer** | Claude API | Spiritual interpretation of the real frequency data |

---

## PART 1 — Run Locally

### Step 1: Install Python (if you don't have it)
Download from https://www.python.org/downloads/ — get Python 3.10 or newer.

### Step 2: Install ffmpeg (required by yt-dlp)

**macOS:**
```bash
brew install ffmpeg
```

**Windows:**
Download from https://ffmpeg.org/download.html → add to PATH.
Or use: `winget install ffmpeg`

**Linux:**
```bash
sudo apt install ffmpeg
```

### Step 3: Set up the backend

Open a terminal in the `backend/` folder:

```bash
# Create a virtual environment (recommended)
python -m venv venv

# Activate it:
# macOS/Linux:
source venv/bin/activate
# Windows:
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Step 4: Start the backend server

```bash
python server.py
```

You should see:
```
🎵 RESONANCE backend starting on port 5000
```

### Step 5: Open the frontend

Open `frontend/index.html` in your browser.

- The **Backend URL** field should already say `http://localhost:5000`
- Click **Check Connection** — the dot should turn **green**
- Upload a song or paste a YouTube URL and click **Begin Frequency Analysis**

---

## PART 2 — Deploy to Railway (Live Website)

Railway gives you a free hosted backend so your site works from anywhere.

### Step 1: Create a free Railway account
Go to https://railway.app and sign up with GitHub.

### Step 2: Push backend to GitHub

```bash
# In the backend/ folder:
git init
git add .
git commit -m "RESONANCE backend"
```

Create a new repo at https://github.com/new, then:
```bash
git remote add origin https://github.com/YOUR_USERNAME/resonance-backend.git
git push -u origin main
```

### Step 3: Deploy on Railway

1. Go to https://railway.app/new
2. Click **Deploy from GitHub repo**
3. Select your `resonance-backend` repo
4. Railway auto-detects the `Procfile` and `requirements.txt`
5. In **Settings → Variables**, add:
   ```
   PORT = 5000
   ```
6. Click **Deploy** — Railway builds and starts your server
7. Go to **Settings → Networking → Generate Domain**
   - You'll get a URL like: `https://resonance-backend-production.up.railway.app`

### Step 4: Update the frontend

In `frontend/index.html`, change the default backend URL:
```html
<input type="text" id="backendUrl" value="https://YOUR-RAILWAY-URL.up.railway.app" ...>
```

### Step 5: Host the frontend (free options)

**Option A — GitHub Pages (easiest):**
1. Create a new GitHub repo named `resonance`
2. Drop `frontend/index.html` in it
3. Go to Settings → Pages → Deploy from branch `main`
4. Your site is live at `https://YOUR_USERNAME.github.io/resonance`

**Option B — Netlify:**
1. Go to https://netlify.com → drag and drop the `frontend/` folder
2. Instant live URL

---

## Troubleshooting

| Problem | Fix |
|---|---|
| Status dot is red | Make sure `python server.py` is running in the backend folder |
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` again inside the venv |
| YouTube download fails | Run `pip install -U yt-dlp` to update yt-dlp |
| ffmpeg not found | Install ffmpeg and make sure it's in your system PATH |
| CORS error in browser | Backend must be running; check the URL has no trailing slash |
| Analysis is slow | Normal — librosa loads the audio fully before analyzing |

---

## Project Structure

```
resonance/
├── backend/
│   ├── server.py          ← Main Flask API server
│   ├── requirements.txt   ← Python dependencies
│   ├── Procfile           ← Railway/Heroku start command
│   └── railway.toml       ← Railway config (installs ffmpeg)
└── frontend/
    └── index.html         ← Complete single-file frontend app
```

---

## How the Analysis Works

1. **File upload** → sent to `/analyze/file` → librosa decodes audio → FFT runs → 24-band spectrum computed → solfeggio alignment checked → vibe score calculated
2. **YouTube URL** → sent to `/analyze/youtube` → yt-dlp downloads MP3 → same librosa pipeline → result returned
3. **AI layer** → real measured data is sent to Claude API → Claude interprets the numbers spiritually → chakras, guidance, and frequency names are displayed

The vibe score is calculated from:
- Tuning standard (432 Hz = +20 pts)
- Solfeggio frequency matches (+8 pts each)
- Sub-bass energy (high sub-bass = −15 pts)
- Spectral brightness (brighter = more points)
