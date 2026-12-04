
FROM python:3.12-slim

# Direktori kerja aplikasi
WORKDIR /app

# Hindari file bytecode dan aktifkan log langsung
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Install dependencies
COPY requirements.txt .

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Salin source code project
COPY . .

# Port FastAPI
EXPOSE 8000

# Jalankan FastAPI
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
