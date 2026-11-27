"""
waste_classifier.py
--------------------
AI waste image classification using the Hugging Face model
`prithivMLmods/Trash-Net`.

Design notes (beginner friendly):
- The model is loaded LAZILY (only the first time someone classifies an
  image), so the dashboard starts instantly and still works even if
  `transformers` / `torch` are not installed.
- All problems (missing libraries, bad image, model download failure) are
  turned into a ClassifierError with a readable message. app.py shows that
  message to the user instead of crashing.
- The model may be wrong sometimes. The confidence percentage is shown so
  users can judge how reliable a prediction is.
"""

import io
import threading

MODEL_NAME = "prithivMLmods/Trash-Net"
MAX_FILE_BYTES = 8 * 1024 * 1024          # 8 MB upload limit
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP", "GIF"}

# Disposal suggestions keyed by lower-case label keywords.
DISPOSAL_TIPS = {
    "plastic":   "Rinse and place in the DRY waste (blue) bin for recycling. Avoid soiled or single-use plastic bags.",
    "metal":     "Place in the DRY waste (blue) bin. Empty and rinse cans first; hand scrap metal to a recycler.",
    "glass":     "Put in the DRY waste (blue) bin or a glass collection point. Wrap broken glass in paper to protect workers.",
    "paper":     "Keep it dry and put it in the DRY waste (blue) bin for paper recycling.",
    "cardboard": "Flatten the box, keep it dry and put it in the DRY waste (blue) bin for recycling.",
    "trash":     "Non-recyclable item. Place in the general waste bin. Do not mix with wet/kitchen waste.",
    "organic":   "Put in the WET waste (green) bin or compost it.",
    "biodegradable": "Put in the WET waste (green) bin or compost it.",
}
DEFAULT_TIP = "Category not recognised. When unsure, check local municipal segregation guidelines before disposal."

_pipeline = None
_lock = threading.Lock()


class ClassifierError(Exception):
    """Raised with a user-friendly message when classification cannot be done."""


def _get_pipeline():
    """Load the Hugging Face image-classification pipeline once and reuse it."""
    global _pipeline
    if _pipeline is not None:
        return _pipeline
    with _lock:
        if _pipeline is not None:
            return _pipeline
        try:
            from transformers import pipeline
        except ImportError:
            raise ClassifierError(
                "The AI libraries are not installed. Run: pip install transformers torch pillow"
            )
        try:
            _pipeline = pipeline("image-classification", model=MODEL_NAME)
        except Exception as exc:
            raise ClassifierError(
                "Could not load the AI model. The first run needs an internet "
                f"connection to download it. Details: {exc}"
            )
    return _pipeline


def disposal_tip(label):
    """Return a disposal suggestion for a predicted label."""
    low = str(label).lower()
    for key, tip in DISPOSAL_TIPS.items():
        if key in low:
            return tip
    return DEFAULT_TIP


def load_image(file_bytes):
    """Validate the upload and return a PIL RGB image, or raise ClassifierError."""
    if not file_bytes:
        raise ClassifierError("The uploaded file is empty.")
    if len(file_bytes) > MAX_FILE_BYTES:
        raise ClassifierError("The image is too large. Please upload an image under 8 MB.")
    try:
        from PIL import Image, UnidentifiedImageError
    except ImportError:
        raise ClassifierError("Pillow is not installed. Run: pip install pillow")
    try:
        img = Image.open(io.BytesIO(file_bytes))
        fmt = img.format
        img.load()  # forces full decode so corrupt files fail here
    except (UnidentifiedImageError, OSError, ValueError):
        raise ClassifierError("This file is not a valid image. Please upload a JPG, PNG or WEBP photo.")
    if fmt not in ALLOWED_FORMATS:
        raise ClassifierError("Unsupported image format. Please upload a JPG, PNG or WEBP photo.")
    return img.convert("RGB")


def classify_image(file_bytes, top_k=3):
    """
    Classify an image (raw bytes).

    Returns:
    {
      "category": "plastic", "confidence": 87.4,
      "disposal_tip": "...",
      "top_predictions": [{"label": "...", "confidence": 87.4}, ...]
    }
    """
    img = load_image(file_bytes)
    clf = _get_pipeline()
    try:
        results = clf(img, top_k=top_k)
    except Exception as exc:
        raise ClassifierError(f"The model could not process this image. Details: {exc}")
    if not results:
        raise ClassifierError("The model returned no prediction for this image.")

    top = [{"label": r["label"], "confidence": round(float(r["score"]) * 100, 1)} for r in results]
    best = top[0]
    return {
        "category": best["label"],
        "confidence": best["confidence"],
        "disposal_tip": disposal_tip(best["label"]),
        "low_confidence": best["confidence"] < 50,
        "top_predictions": top,
    }
