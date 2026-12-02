from contextlib import asynccontextmanager
from typing import Annotated
import os

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from pydantic import BaseModel, ConfigDict, Field

from ai_service import SignLanguageAI


# ==================================================
# Settings
# ==================================================

MAX_FRAMES = 300

DEFAULT_ORIGINS = (
    "http://localhost:3000,"
    "http://127.0.0.1:3000,"
    "http://localhost:5173,"
    "http://127.0.0.1:5173"
)

ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "AI_ALLOWED_ORIGINS",
        DEFAULT_ORIGINS,
    ).split(",")
    if origin.strip()
]


# ==================================================
# AI Model Initialization
# ==================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    print("Loading SignLanguageAI...")

    app.state.ai = SignLanguageAI()

    print("SignLanguageAI: READY")

    yield

    del app.state.ai


app = FastAPI(
    title="Sonmalitgi AI API",
    description=(
        "Korean Sign Language Recognition "
        "and Posture Feedback"
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ==================================================
# CORS
# ==================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


# ==================================================
# Request Schema
# ==================================================

LandmarkFrame = Annotated[
    list[float],
    Field(
        min_length=128,
        max_length=128,
    ),
]


class RecognitionRequest(BaseModel):

    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        allow_inf_nan=False,
    )

    landmarks: Annotated[
        list[LandmarkFrame],
        Field(
            min_length=1,
            max_length=MAX_FRAMES,
        ),
    ]


class FeedbackRequest(RecognitionRequest):

    target: Annotated[
        int,
        Field(
            ge=1,
            le=12,
        ),
    ]


# ==================================================
# Validation Error Handling
# ==================================================

@app.exception_handler(RequestValidationError)
async def validation_error_handler(
    request: Request,
    exc: RequestValidationError,
):

    errors = [
        {
            "location": list(error["loc"]),
            "message": error["msg"],
            "type": error["type"],
        }
        for error in exc.errors()
    ]

    return JSONResponse(
        status_code=422,
        content={
            "detail": errors,
        },
    )


# ==================================================
# Health Check
# ==================================================

@app.get("/health")
def health():

    return {
        "status": "ready",
        "service": "sonmalitgi-ai",
        "recognition_model": "v9_medium_mirror",
        "feedback_engine": "v4",
        "supported_classes": list(range(1, 13)),
        "input_features": 128,
        "max_frames": MAX_FRAMES,
    }


# ==================================================
# Sign Language Recognition
# ==================================================

@app.post("/recognize")
def recognize(data: RecognitionRequest):

    try:

        return app.state.ai.recognize(
            data.landmarks
        )

    except ValueError as e:

        raise HTTPException(
            status_code=422,
            detail=str(e),
        ) from e


# ==================================================
# Posture Feedback
# ==================================================

@app.post("/feedback")
def feedback(data: FeedbackRequest):

    try:

        return app.state.ai.feedback(
            data.landmarks,
            target=data.target,
        )

    except ValueError as e:

        raise HTTPException(
            status_code=422,
            detail=str(e),
        ) from e


# ==================================================
# Integrated Analysis
# ==================================================

@app.post("/analyze")
def analyze(data: FeedbackRequest):

    try:

        return app.state.ai.analyze(
            data.landmarks,
            target=data.target,
        )

    except ValueError as e:

        raise HTTPException(
            status_code=422,
            detail=str(e),
        ) from e
