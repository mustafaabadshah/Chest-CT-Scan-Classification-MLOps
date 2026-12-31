FROM python:3.10-slim
WORKDIR /app
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt
COPY app.py .
COPY src ./src
COPY templates ./templates
COPY model ./model
ENV PYTHONPATH=/app/src
RUN groupadd -r appuser && useradd -r -g appuser -d /app -s /sbin/nologin appuser
RUN chown -R appuser:appuser /app
EXPOSE 8080
USER appuser
CMD ["python", "app.py"]