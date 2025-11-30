from fastapi import FastAPI
from .routes import health

app = FastAPI(title="Voice Clone Hybrid API")

# Router'ları ekle
app.include_router(health.router)


# Lokal test için:
# uvicorn api.app.main:app --reload
