# docker build -t bright-masker .
# docker run --gpus all -p 8000:8000 -v "$PWD/models:/app/models:ro" bright-masker
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py config.yaml ./
COPY masker masker
COPY static static
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
