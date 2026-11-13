from fastapi import FastAPI
from models.database import init_db
from app.api.line_webhook import router as webhook_router
from app.worker import router as worker_router

app = FastAPI(title="FoR Backend API", version="1.0.0")
app.include_router(webhook_router)
app.include_router(worker_router)

@app.on_event("startup")
async def on_startup():
    await init_db()

@app.get("/")
def read_root():
    return {"status": "running", "message": "Initiated FoR Backend API"}

@app.get("/health")
def health_check():
    return {"status": "ok"}