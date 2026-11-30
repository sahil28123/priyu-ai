FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Bake the sentiment model into the image so inference works offline.
ENV SENTIMENT_MODEL_DIR=/app/models/sentiment
RUN python scripts/download_model.py
ENV HOST=0.0.0.0 PORT=4000
EXPOSE 4000
CMD ["python", "-m", "app"]
