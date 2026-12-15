(
echo FROM python:3.12-slim
echo.
echo ENV PYTHONDONTWRITEBYTECODE=1 \
    echo     PYTHONUNBUFFERED=1 \
    echo     PIP_NO_CACHE_DIR=1 \
    echo     GRADIO_SERVER_NAME=0.0.0.0 \
    echo     GRADIO_SERVER_PORT=7860
echo.
echo WORKDIR /app
echo.
echo RUN apt-get update ^&^& apt-get install -y --no-install-recommends libgomp1 ^&^& rm -rf /var/lib/apt/lists/*
echo.
echo COPY requirements.txt .
echo RUN pip install --upgrade pip ^&^& pip install -r requirements.txt
echo.
echo COPY app/ ./app/
echo COPY artifacts/ ./artifacts/
echo.
echo EXPOSE 7860
echo.
echo CMD ["python", "-m", "app.gradio_app"]
) > Dockerfile