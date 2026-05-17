import base64
import json
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from inference import SignLanguageDetector
from llm_processor import LLMProcessor
from tts_processor import TTSProcessor


class SentenceRequest(BaseModel):
    words: list[str] = Field(default_factory=list)
    language: str = "English"
    confidences: list[float] | None = None


class SpeechRequest(BaseModel):
    text: str
    language: str = "English"


@asynccontextmanager
async def lifespan(app: FastAPI):
    detector = SignLanguageDetector()
    llm = LLMProcessor()
    tts = TTSProcessor()

    app.state.detector = detector
    app.state.llm = llm
    app.state.tts = tts

    print("Sign language backend ready")
    print(f"LLM provider: {llm.provider_name}")
    print(f"TTS provider: {tts.provider_name}")
    yield


app = FastAPI(title="Sign Language Interpreter API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def encode_frame(frame: np.ndarray | None) -> str | None:
    if frame is None:
        return None
    ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    if not ok:
        return None
    return base64.b64encode(buffer).decode("utf-8")


@app.get("/health")
async def health():
    llm = app.state.llm
    tts = app.state.tts
    return {
        "status": "ok",
        "llm_provider": llm.provider_name,
        "llm_available": llm.is_available,
        "tts_provider": tts.provider_name,
        "tts_available": tts.is_available,
    }


@app.post("/api/sentence")
async def sentence(request: SentenceRequest):
    llm = app.state.llm
    sentence_text = llm.words_to_sentence(
        request.words,
        language=request.language,
        confidences=request.confidences,
    )
    return {
        "sentence": sentence_text,
        "provider": llm.provider_name,
    }


@app.post("/api/speech")
async def speech(request: SpeechRequest):
    tts = app.state.tts
    try:
        return tts.synthesize(request.text, request.language)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Speech synthesis failed: {exc}") from exc


@app.websocket("/ws/sign")
async def sign_language_ws(websocket: WebSocket):
    await websocket.accept()
    detector: SignLanguageDetector = app.state.detector

    try:
        while True:
            try:
                raw_data = await websocket.receive_text()

                try:
                    payload = json.loads(raw_data)
                except json.JSONDecodeError:
                    await websocket.send_json({"error": "Invalid JSON payload"})
                    continue

                frame_b64 = payload.get("frame")
                if not frame_b64:
                    await websocket.send_json({"error": "Missing frame"})
                    continue

                try:
                    img_data = base64.b64decode(frame_b64)
                    nparr = np.frombuffer(img_data, np.uint8)
                    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                except Exception:
                    frame = None

                if frame is None:
                    await websocket.send_json({"error": "Invalid frame"})
                    continue

                result = detector.process_frame(frame)
                await websocket.send_json(
                    {
                        "word": result["word"],
                        "accepted_word": result["accepted_word"],
                        "accepted_confidence": result["accepted_confidence"],
                        "sequence": list(result["sequence"]),
                        "paused": bool(result["paused"]),
                        "confidence": float(result["confidence"]),
                        "annotated": encode_frame(result["annotated_frame"]),
                        "status": "recognizing",
                    }
                )
            except Exception as exc:
                print(f"WebSocket frame processing error: {exc}")
                await websocket.send_json({"error": f"Frame processing failed: {exc}"})
    except WebSocketDisconnect:
        print("Client disconnected")
    finally:
        detector.reset_sentence()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
