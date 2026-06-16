# Use a slim Python image for production
FROM python:3.11-slim

# Install system dependencies and uv
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.cargo/bin:${PATH}"

# Set the working directory
WORKDIR /app

# Copy dependency files
COPY requirements.txt .

# Install dependencies using uv
RUN uv pip install --system -r requirements.txt
RUN uv pip install --system lightgbm xgboost

# Copy the project files
COPY . .

# Create necessary directories
RUN mkdir -p logs outputs models

# Default command to run training
# In a real system, this might be a web server or a worker
CMD ["python", "src/train.py"]
