# TODO: Configure dependencies and API entrypoint.

FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p models logs monitoring visualizations

EXPOSE 5000

CMD ["python", "app.py"]
