from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from api.system import router as system_router
from api.inference import router as inference_router
from core.logging import setup_logging
from app.core.model_registry import load_all_models


logger = setup_logging(name="app", level="INFO")

app = FastAPI(title="Diabetic Retinopathy Detection API")


@app.on_event("startup")
def startup_event():
    logger.info("🚀 Starting application...")

    load_all_models()

    logger.info("✅ All models loaded. Application ready.")


origins = [
    "http://127.0.0.1:5500",
    "http://localhost:5500",
    "http://localhost:8000",
    "*",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(system_router, prefix="/api/v1")
app.include_router(inference_router, prefix="/api/v1")
