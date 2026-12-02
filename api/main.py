from contextlib import asynccontextmanager
from io import BytesIO
from typing import Annotated, Literal

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from src.database import (
    get_pending_reviews,
    get_prediction_image,
    get_predictions,
    init_db,
    save_prediction,
    save_review,
)
from src.predict_image import WastePredictor
from src.prepare_model import CLASSES

MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_PIXELS = 20_000_000

# =============================================================================
# OPENAPI TAG METADATA
# =============================================================================
tags_metadata = [
    {
        "name": "System & Diagnostics",
        "description": "Health checks, hardware runtime status, and model metadata.",
    },
    {
        "name": "Inference & Selective Sorting",
        "description": "Real-time waste image classification with the **95% Confidence Gating** engine.",
    },
    {
        "name": "Review Bin (Human-in-the-Loop)",
        "description": "Queue management and manual verification endpoints for low-confidence detections.",
    },
    {
        "name": "Audit Trail & Storage",
        "description": "Query prediction logs and retrieve image BLOBs stored in SQLite.",
    },
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    app.state.predictor = WastePredictor()
    print("Waste classification model loaded.")
    yield
    del app.state.predictor


app = FastAPI(
    title="♻️ Smart Waste Sorting AI — Decision Engine",
    description="""
### Autonomous Waste Sorting with a Selective Review Bin
* **Architecture:** MobileNetV3-Small (Fine-tuned on 6 Waste Classes)
* **Selective Gate Policy:** $\\ge 95\\%$ Confidence $\\rightarrow$ `auto_sort` | $< 95\\%$ Confidence $\\rightarrow$ `review`
* **Audit Storage:** SQLite database with embedded binary image BLOBs
    """,
    version="1.0.0",
    openapi_tags=tags_metadata,
    docs_url=None,  # Custom dark Swagger UI served at /docs
    redoc_url=None,
    lifespan=lifespan,
)


# =============================================================================
# ROOT REDIRECT (Fixes 404 on home URL)
# =============================================================================
@app.get("/", include_in_schema=False)
def root():
    """Redirects base URL straight to the interactive API documentation."""
    return RedirectResponse(url="/docs")


# =============================================================================
# CUSTOM DARK-THEMED SWAGGER UI
# =============================================================================
@app.get("/docs", include_in_schema=False)
async def custom_swagger_ui_html():
    swagger_html = get_swagger_ui_html(
        openapi_url=app.openapi_url,
        title=f"{app.title} — Swagger UI",
        swagger_favicon_url="https://fastapi.tiangolo.com/img/favicon.png",
    )

    custom_css = """
    <style>
        body { background-color: #0b0f19 !important; color: #f8fafc !important; }
        .swagger-ui .topbar { display: none !important; }
        .swagger-ui .info { margin: 30px 0 !important; }
        .swagger-ui .info .title { color: #10b981 !important; font-weight: 800 !important; }
        .swagger-ui .info p, .swagger-ui .info li { color: #94a3b8 !important; }
        .swagger-ui .opblock-tag { color: #f1f5f9 !important; border-bottom: 1px solid #1f2937 !important; }
        .swagger-ui .opblock-tag small { color: #64748b !important; }
        .swagger-ui .opblock { background: #141c2e !important; border-color: #1f2937 !important; box-shadow: none !important; border-radius: 10px !important; margin-bottom: 14px !important; }
        .swagger-ui .opblock .opblock-summary-operation-id, 
        .swagger-ui .opblock .opblock-summary-path, 
        .swagger-ui .opblock .opblock-summary-description { color: #cbd5e1 !important; font-weight: 600 !important; }
        .swagger-ui .opblock .opblock-summary { border-color: #1f2937 !important; }
        .swagger-ui section.models { background: #141c2e !important; border-color: #1f2937 !important; border-radius: 10px !important; }
        .swagger-ui section.models h4 { color: #f1f5f9 !important; }
        .swagger-ui .model-box { background: #111827 !important; }
        .swagger-ui .opblock-body { background: #0f172a !important; color: #cbd5e1 !important; }
        .swagger-ui table thead tr td, .swagger-ui table thead tr th { color: #94a3b8 !important; border-bottom: 1px solid #1f2937 !important; }
        .swagger-ui .parameter__name { color: #f1f5f9 !important; }
        .swagger-ui .parameter__type { color: #38bdf8 !important; }
        .swagger-ui input[type=text], .swagger-ui select { background: #1e293b !important; color: #f1f5f9 !important; border: 1px solid #334155 !important; border-radius: 6px !important; }
        .swagger-ui .btn { border-radius: 6px !important; }
        .swagger-ui .btn.execute { background-color: #10b981 !important; border-color: #10b981 !important; color: #fff !important; }
        .swagger-ui .responses-inner { background: #111827 !important; }
        .swagger-ui .response-col_status { color: #38bdf8 !important; }
        .swagger-ui .highlight-code pre { background: #0b0f19 !important; }
    </style>
    """
    
    html_content = swagger_html.body.decode("utf-8").replace("</head>", f"{custom_css}</head>")
    return HTMLResponse(content=html_content)


# =============================================================================
# SYSTEM ENDPOINTS
# =============================================================================
@app.get("/health", tags=["System & Diagnostics"], summary="System Health Probe")
def health():
    """Verify backend responsiveness and neural network weight availability in memory."""
    return {"status": "ok", "model_loaded": True}


@app.get("/model-info", tags=["System & Diagnostics"], summary="Model & Policy Metadata")
def model_info(request: Request):
    """Returns the backbone architecture name, input resolution, target classes, and the confidence cutoff."""
    return {
        "model_name": "MobileNetV3-Small",
        "classes": CLASSES,
        "review_threshold": request.app.state.predictor.threshold,
        "input_size": [224, 224],
    }


# =============================================================================
# INFERENCE ENDPOINT
# =============================================================================
@app.post("/predict", tags=["Inference & Selective Sorting"], summary="Classify Waste Image")
def predict(
    request: Request,
    file: Annotated[UploadFile, File(description="Upload an image file (JPEG, PNG, WEBP) under 10MB")],
):
    """
    Ingests a raw waste photo, applies EXIF transposition, computes Softmax probabilities,
    applies the 0.95 threshold gate (`auto_sort` vs `review`), and persists the transaction to SQLite.
    """
    try:
        contents = file.file.read(MAX_FILE_BYTES + 1)

        if not contents:
            raise HTTPException(status_code=400, detail="The file is empty.")

        if len(contents) > MAX_FILE_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Upload an image smaller than 10 MB.",
            )

        try:
            with Image.open(BytesIO(contents)) as image:
                if image.format not in {"JPEG", "PNG", "WEBP"}:
                    raise HTTPException(
                        status_code=415,
                        detail="Supported image formats: JPEG, PNG and WEBP.",
                    )

                if image.width * image.height > MAX_PIXELS:
                    raise HTTPException(
                        status_code=413,
                        detail="Image must contain no more than 20 million pixels.",
                    )

                image.load()
                result = request.app.state.predictor.predict(image)

        except (
            UnidentifiedImageError,
            OSError,
            ValueError,
            Image.DecompressionBombError,
        ) as error:
            raise HTTPException(
                status_code=400,
                detail="The image could not be read. Try another image.",
            ) from error

        prediction_id = save_prediction(
            filename=file.filename,
            image_bytes=contents,
            result=result,
        )

        return {"prediction_id": prediction_id, **result}

    finally:
        file.file.close()


# =============================================================================
# REVIEW BIN ENDPOINTS
# =============================================================================
class ReviewRequest(BaseModel):
    reviewed_label: Literal[
        "cardboard",
        "glass",
        "metal",
        "paper",
        "plastic",
        "trash",
        "unsupported",
    ]


@app.get("/reviews", tags=["Review Bin (Human-in-the-Loop)"], summary="Fetch Pending Reviews")
def pending_reviews(
    limit: int = Query(default=50, ge=1, le=200, description="Max pending items to return"),
):
    """Retrieves all items flagged as `review` where human operator confirmation is still pending."""
    records = get_pending_reviews(limit)
    return {
        "returned_count": len(records),
        "reviews": records,
    }


@app.post("/reviews/{prediction_id}", tags=["Review Bin (Human-in-the-Loop)"], summary="Submit Human Verification")
def submit_review(prediction_id: int, review: ReviewRequest):
    """
    Submits the verified label from the human operator, closing out the item from the Review Bin queue
    and recording a timestamped audit entry.
    """
    try:
        result = save_review(
            prediction_id=prediction_id,
            reviewed_label=review.reviewed_label,
        )
    except ValueError as error:
        raise HTTPException(
            status_code=409, detail=str(error)
        ) from error

    if result is None:
        raise HTTPException(
            status_code=404, detail="Prediction not found."
        )

    return {"message": "Review saved successfully.", **result}


# =============================================================================
# AUDIT & STORAGE ENDPOINTS
# =============================================================================
@app.get("/predictions", tags=["Audit Trail & Storage"], summary="Retrieve Prediction Logs")
def prediction_history(
    limit: int = Query(default=50, ge=1, le=200, description="Max audit rows to retrieve"),
):
    """Fetches historical classification records including timestamps, model confidences, and review labels."""
    records = get_predictions(limit=limit)
    return {
        "returned_count": len(records),
        "predictions": records,
    }


@app.get("/predictions/{prediction_id}/image", tags=["Audit Trail & Storage"], summary="Retrieve Stored Image BLOB")
def prediction_image(prediction_id: int):
    """Retrieves the raw image binary stored in the SQLite database and returns it as a formatted PNG."""
    contents = get_prediction_image(prediction_id)

    if contents is None:
        raise HTTPException(
            status_code=404, detail="Prediction image not found."
        )

    with Image.open(BytesIO(contents)) as image:
        image = image.convert("RGB")
        buffer = BytesIO()
        image.save(buffer, format="PNG")

    return Response(
        content=buffer.getvalue(),
        media_type="image/png",
    )