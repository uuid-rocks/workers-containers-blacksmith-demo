# ================================ #
# ======== Build Stage ========== #
# ================================ #
FROM public.ecr.aws/docker/library/python:3.11-alpine3.22 AS builder

# Install build dependencies
RUN apk add --no-cache \
	build-base \
	linux-headers \
	libffi-dev \
	openssl-dev

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

# Set working directory
WORKDIR /app

# Copy dependency files
COPY pyproject.toml uv.lock ./

# Install dependencies
RUN --mount=type=cache,target=/root/.cache/uv \
	CMAKE_BUILD_PARALLEL_LEVEL=$(nproc) \
	uv sync --frozen --no-dev --compile-bytecode \
	&& find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true


# ================================ #
# ======= Production Stage ======= #
# ================================ #
FROM public.ecr.aws/docker/library/python:3.11-alpine3.22

# Install minimal runtime dependencies for OpenCV headless
RUN apk add --no-cache \
	libstdc++ \
	libgomp \
	&& rm -rf /var/cache/apk/*

# Install uv in production stage
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

# Set working directory
WORKDIR /app

# Copy virtual environment from builder stage
COPY --from=builder /app/.venv /app/.venv

# Copy application code
COPY container_src/ ./src/
COPY model/ ./model/

# Make sure we use the virtual environment
ENV PATH="/app/.venv/bin:$PATH"

# Set environment variables for Railway
ENV PYTHONPATH=/app
ENV PORT=4000

# Expose the port
EXPOSE $PORT

# Health check
HEALTHCHECK --interval=10s --timeout=10s --start-period=2s --retries=3 \
	CMD wget --no-verbose --tries=1 --spider http://127.0.0.1:${PORT}/health || exit 1

# Run the FastAPI application
CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "4000"]
