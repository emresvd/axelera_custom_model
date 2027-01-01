FROM python:3.10-slim

# Core dependencies (Video/Image processing libraries - may be required by OpenCV, etc.)
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Axelera SDK installations
# In a real environment, this will look like: pip install axelera-voyager axelera-compiler, etc.
RUN pip3 install setuptools pyyaml

WORKDIR /app

# Copy project files into the container
COPY . /app/

# Run the Python script when the container starts
CMD ["python3", "deploy_custom_model.py"]
