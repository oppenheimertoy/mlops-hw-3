FROM python:3.11.9-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY services/domain_api/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY services/domain_api /app/domain_api
COPY data/service_state.json /app/data/service_state.json

RUN mkdir -p /data
EXPOSE 8081

CMD ["uvicorn", "domain_api.main:app", "--host", "0.0.0.0", "--port", "8081"]
