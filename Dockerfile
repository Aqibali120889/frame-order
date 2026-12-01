FROM python:3.11-slim

WORKDIR /app

# Install system dependencies (OpenCV needs libgl1 and libglib2.0-0)
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy the solution
COPY order.py ./

# Run the solution on the mounted frames directory
CMD ["python", "order.py", "/frames"]
