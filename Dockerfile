FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
EXPOSE 8767

CMD ["python", "-m", "llm_gateway", "serve", "--host", "0.0.0.0", "--port", "8767", "--no-open"]
