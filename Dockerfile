FROM python:3.12-slim

WORKDIR /app

# Install C++17 compiler with OpenMP (libgomp) and CMake
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    && rm -rf /var/lib/apt/lists/*

# Install Python runtime dependencies first for better Docker layer caching
COPY requirements.txt ./
RUN pip install --no-cache-dir --default-timeout=120 --retries=5 -r requirements.txt

# Build and verify the C++/OpenMP engine for Linux
COPY CMakeLists.txt ./
COPY include ./include
COPY src ./src
COPY tests ./tests
RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
    && cmake --build build --parallel \
    && ctest --test-dir build --output-on-failure

# Copy dashboard backend and frontend
COPY backend ./backend
COPY frontend ./frontend

ENV PORT=8000
EXPOSE 8000

# Single worker with threads keeps in-memory job state shared across polling requests
CMD ["sh", "-c", "gunicorn --workers 1 --threads 8 --timeout 180 --bind 0.0.0.0:${PORT} --chdir backend app:app"]
