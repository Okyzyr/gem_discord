FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl tzdata && \
    update-ca-certificates && rm -rf /var/lib/apt/lists/*
ENV TZ=Europe/Warsaw
WORKDIR /app
COPY . .
RUN pip install -r requirements.txt
CMD ["python", "app.py"]