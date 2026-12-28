FROM python:3.10-slim
WORKDIR /app
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt
COPY app.py .
COPY src ./src
COPY templates ./templates
COPY model ./model
ENV PYTHONPATH=/app/src
EXPOSE 8080
CMD ["python", "app.py"]