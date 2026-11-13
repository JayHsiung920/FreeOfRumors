from dotenv import load_dotenv
import os

load_dotenv()

class Settings:
    LINE_CHANNEL_SECRET = os.getenv("LINE_CHANNEL_SECRET")
    LINE_CHANNEL_ACCESS_TOKEN = os.getenv("LINE_CHANNEL_ACCESS_TOKEN")
    
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

    DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://user:password@localhost:5432/for6969")

settings = Settings()

GOOGLE_API_KEY = settings.GOOGLE_API_KEY

GCP_PROJECT_ID = os.getenv("GCP_PROJECT_ID", "")
GCP_LOCATION = os.getenv("GCP_LOCATION", "asia-east1")
# Vertex AI Gemini 模型只在 us-central1 支援，與 Cloud Tasks/Cloud SQL region 分開
VERTEX_AI_LOCATION = os.getenv("VERTEX_AI_LOCATION", "us-central1")

# Generative model for scoring and media extraction. gemini-2.5-flash was retired on
# Vertex AI on 2026-10-20; the gemini-3.x models are served from the "global" location,
# separate from VERTEX_AI_LOCATION (which the embedding model still uses). Both are env
# vars so a future retirement can be handled by changing Cloud Run config, not code.
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
GEMINI_LOCATION = os.getenv("GEMINI_LOCATION", "global")

WORKER_URL = os.getenv("WORKER_URL", "")
CLOUD_TASKS_QUEUE = os.getenv("CLOUD_TASKS_QUEUE", "for-worker-queue")
WORKER_SHARED_SECRET = os.getenv("WORKER_SHARED_SECRET", "")

# LINE 原生媒體上傳的 GCS 中轉 bucket（webhook 上傳、worker 用 Part.from_uri() 讀取）
GCS_MEDIA_BUCKET = os.getenv("GCS_MEDIA_BUCKET", "")