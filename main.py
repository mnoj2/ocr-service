from contextlib import asynccontextmanager
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from paddleocr import PaddleOCR
from PIL import Image
import numpy as np
import cv2
import io
import re
import logging

logger = logging.getLogger(__name__)
ocr: PaddleOCR = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global ocr
    ocr = PaddleOCR(use_angle_cls=True, lang='en')
    yield


app = FastAPI(title="ShiftOne OCR Service", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5005", "https://localhost:7236"],
    allow_methods=["POST"],
    allow_headers=["*"]
)

SKIP_WORDS = {
    "shiftone", "employee registration form", "name", "email",
    "phone", "role", "signature", "date", "photo", "page 1/5"
}


class ParsedUser(BaseModel):
    name: str = ""
    email: str = ""
    phone: str = ""
    role: str = ""


def preprocess(image_np: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
    gray = cv2.equalizeHist(gray)
    gray = cv2.fastNlMeansDenoising(gray, h=10)
    h, w = gray.shape
    if w < 1000:
        gray = cv2.resize(gray, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def parse_user(lines: list[str], full_text: str) -> ParsedUser:
    name = ""
    for i, line in enumerate(lines):
        if line.lower().strip() == "name":
            prev = lines[i - 1].strip() if i > 0 else ""
            nxt  = lines[i + 1].strip() if i + 1 < len(lines) else ""
            name = prev if prev and prev.lower() not in SKIP_WORDS else nxt
            break

    email_match = re.search(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}', full_text)
    phone_match = re.search(r'\b\d{10}\b', full_text)
    role_match  = re.search(r'\b(worker|supervisor|admin)\b', full_text, re.IGNORECASE)

    return ParsedUser(
        name=name,
        email=email_match.group(0) if email_match else "",
        phone=phone_match.group(0) if phone_match else "",
        role=role_match.group(1).capitalize() if role_match else ""
    )


@app.post("/extract", response_model=ParsedUser)
async def extract(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        image_np = preprocess(np.array(image))

        result = ocr.ocr(image_np, cls=True)
        lines = [line[1][0].strip() for block in result for line in block]
        full_text = " ".join(lines)

        return parse_user(lines, full_text)

    except Exception as e:
        logger.error("OCR failed: %s", str(e))
        raise HTTPException(status_code=500, detail="OCR extraction failed")