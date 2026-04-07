from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from api.system import router as system_router
from core.logging import setup_logging

logger = setup_logging(name="app", level="INFO")

app = FastAPI(title="Diabetic Retinopathy Detection API")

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

logger.info("Application startup complete")

# Include routers
app.include_router(system_router, prefix="/api/v1")
