# Sign Language Interpreter

Real-time sign recognition with a FastAPI backend, NVIDIA-powered sentence cleanup/translation, and Luxia Google Cloud TTS for multilingual audio.

## Features

- Live webcam signing with WebSocket streaming
- Real-time predicted word feedback with confidence percentages
- Session transcript that avoids consecutive duplicate accepted words
- Sentence cleanup and translation through NVIDIA NIM
- Multilingual audio playback through Luxia TTS
- Responsive dashboard UI for laptop screens

## Current stack

```text
sign-language-interpreter/
├── backend/
│   ├── config.py
│   ├── dataset.py
│   ├── extract.py
│   ├── inference.py
│   ├── llm_processor.py
│   ├── main.py
│   ├── model.py
│   ├── requirements.txt
│   ├── train.py
│   └── tts_processor.py
└── frontend/
    ├── package.json
    ├── vite.config.js
    └── src/
        ├── App.jsx
        ├── index.css
        ├── main.jsx
        └── hooks/
            └── useSignSocket.js
```

## How it works

1. The frontend captures webcam frames and sends them to `WS /ws/sign`.
2. The backend runs sign inference and returns:
   - live prediction
   - accepted word
   - accepted confidence
   - session sequence
   - annotated preview frame
3. When you stop a session, the frontend sends the accepted signs to `POST /api/sentence`.
4. NVIDIA NIM rewrites the gloss-like sign sequence into natural language and translates it when needed.
5. `POST /api/speech` sends the final text to Luxia's Google Cloud TTS bridge and returns playable audio.

## Supported languages

- English
- Korean
- Spanish
- French
- German
- Japanese
- Chinese
- Hindi
- Bengali
- Arabic

## Backend setup

### 1. Create a virtual environment and install dependencies

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment variables

Copy `backend/.env.example` to `backend/.env` and fill in your own keys:

```env
NVIDIA_API_KEY=your_nvidia_key
LUXIA_API_KEY=your_luxia_key
```

Optional:

```env
LUXIA_BASE_URL=https://bridge.luxiacloud.com/luxia/v1
```

## Model checkpoint

The trained checkpoint is not included in GitHub because of file size.

Download the model from your shared Google Drive link :
https://drive.google.com/drive/folders/1yUmkSuftzK8DA0bjt7-aq28I8xT812Uh?usp=drive_link

### 3. Start the API server

```bash
cd backend
python main.py
```

The backend runs on [http://localhost:8000](http://localhost:8000).

Useful endpoints:

- `GET /health`
- `POST /api/sentence`
- `POST /api/speech`
- `WS /ws/sign`

## Frontend setup

```bash
cd frontend
npm install
npm run dev
```

The frontend runs on [http://localhost:3000](http://localhost:3000).

## Training and dataset

This project is currently configured for the Kaggle `asl-signs` dataset with 250 classes.

Expected dataset structure:

```text
backend/data/asl-signs/
├── train.csv
├── sign_to_prediction_index_map.json
└── train_landmark_files/
```

Pre-extract keypoints:

```bash
cd backend
python extract.py
```

Train the model:

```bash
cd backend
python train.py
```

The best checkpoint is saved under `backend/checkpoints/`.

## Notes on accuracy

- If your validation accuracy is around 57%, the UI can still work well, but threshold tuning matters a lot.
- The app already uses lower live thresholds and short stability checks to make transcripts populate more reliably.
- Better data balance, more signer diversity, and cleaner examples will improve results more than frontend changes alone.

## Troubleshooting

- If the camera starts but nothing is recognized, check that the backend is running and the WebSocket connects.
- If translation falls back to plain text, verify `NVIDIA_API_KEY` in `backend/.env`.
- If audio fails, verify `LUXIA_API_KEY` and test `GET /health`.
- If the UI looks stale after a change, refresh the browser after restarting the frontend dev server.
