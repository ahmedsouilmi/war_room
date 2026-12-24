# =================
# STAGE 1: BUILDER (The Factory)
# =================
FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Install uv (the ultra-fast rust package manager)
RUN pip install uv==0.1.10

# Create a virtual environment using uv
RUN uv venv /app/.venv

# Copy requirements first to leverage Docker layer caching!
COPY requirements.txt .

# Install dependencies into the virtual environment
RUN VIRTUAL_ENV=/app/.venv uv pip install -r requirements.txt
# =================
# STAGE 2: RUNTIME (The Production Payload)
# =================
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Add /app/.venv/bin to PATH so we don't have to type the full path to python
ENV PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Create a non-root user for security (industry standard)
RUN useradd -m appuser

# Copy ONLY the virtual environment from the builder stage
COPY --from=builder /app/.venv /app/.venv

# Copy the source code
COPY src/ /app/src/

# Ensure the artifacts directory exists and is owned by our non-root user
RUN mkdir -p /app/artifacts && chown -R appuser:appuser /app

# Switch to the non-root user
USER appuser

# The default command to run when the container starts
CMD ["python", "src/train.py"]
