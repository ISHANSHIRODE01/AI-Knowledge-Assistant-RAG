FROM python:3.10-slim

WORKDIR /app

# Install system dependencies for build and extensions
RUN apt-get update && apt-get install -y build-essential curl

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY ./app ./backend/app
COPY ./data ./data

EXPOSE 8000

ENV PYTHONPATH=/app

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
