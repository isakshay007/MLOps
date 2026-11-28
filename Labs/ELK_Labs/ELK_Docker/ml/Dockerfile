# Runs the monitoring pipeline once and writes logs/ml_monitoring.log for Filebeat
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY air_quality.py monitor.py ./
ENTRYPOINT ["python", "monitor.py"]
