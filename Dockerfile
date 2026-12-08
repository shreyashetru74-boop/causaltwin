FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# pre-compute the twin at build time so the container starts instantly
RUN python run_demo.py
EXPOSE 8501 8000
# dashboard by default; API: docker run -p 8000:8000 causaltwin uvicorn api:app --host 0.0.0.0
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
