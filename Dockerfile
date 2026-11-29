FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
# Install torch from the CPU wheel index first so `sentence-transformers`
# reuses it instead of pulling the CUDA build — the backend runs RAG on CPU
# and the container has no GPU.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch
RUN pip install --no-cache-dir -r requirements.txt

COPY ./src ./src
COPY ./backend ./backend

EXPOSE 8001

CMD ["uvicorn", "backend.app:app", "--host", "0.0.0.0", "--port", "8001"]
