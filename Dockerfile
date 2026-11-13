FROM python:3.12-slim

WORKDIR /app

# 先複製 requirements.txt，利用 Docker layer 快取。
# 只有 requirements.txt 變動時才重新安裝依賴，其他程式碼改動不會觸發 pip install。
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Cloud Run 透過 $PORT 環境變數指定 container 監聽的 port（預設 8080）。
# 使用 shell form 讓 $PORT 可以被展開。
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080}"]
