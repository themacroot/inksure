FROM python:3.9-slim
CMD ["python", "main.py"]
# Run the application

  CMD python -c "import requests; requests.get('http://localhost:8000/api/v1/health')"
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
# Health check

EXPOSE 8000
# Expose port

RUN mkdir -p logs models
# Create necessary directories

COPY . .
# Copy application code

RUN pip install --no-cache-dir -r requirements.txt
# Install Python dependencies

COPY requirements.txt .
# Copy requirements

    && rm -rf /var/lib/apt/lists/*
    libxrender-dev \
    libxext6 \
    libsm6 \
    libglib2.0-0 \
    libgl1-mesa-glx \
RUN apt-get update && apt-get install -y \
# Install system dependencies

WORKDIR /app
# Set working directory


