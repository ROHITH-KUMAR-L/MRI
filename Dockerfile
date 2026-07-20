# syntax=docker/dockerfile:1
FROM python:3.11-slim

# ─── System dependencies ───────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libglib2.0-0 \
    libsm6 \
    libxrender1 \
    libxext6 \
    libgl1-mesa-glx \
    && rm -rf /var/lib/apt/lists/*

# ─── Working directory ────────────────────────────────────────────────────────
WORKDIR /app

# ─── Python dependencies ──────────────────────────────────────────────────────
# Copy requirements first to leverage Docker layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ─── Copy application code ───────────────────────────────────────────────────
COPY . .

# ─── Streamlit configuration ─────────────────────────────────────────────────
RUN mkdir -p /root/.streamlit
RUN echo '\
[server]\n\
port = 7860\n\
enableCORS = false\n\
enableXsrfProtection = false\n\
headless = true\n\
\n\
[theme]\n\
base = "dark"\n\
primaryColor = "#60a5fa"\n\
backgroundColor = "#0f1117"\n\
secondaryBackgroundColor = "#1e2130"\n\
textColor = "#e2e8f0"\n\
' > /root/.streamlit/config.toml

# ─── Expose port ──────────────────────────────────────────────────────────────
EXPOSE 7860

# ─── Entrypoint ───────────────────────────────────────────────────────────────
CMD ["streamlit", "run", "app/app.py", "--server.port=7860", "--server.address=0.0.0.0"]
