FROM python:3.11-slim

WORKDIR /app/code

RUN pip install --no-cache-dir \
    torch --index-url https://download.pytorch.org/whl/cpu \
    fastapi uvicorn pandas scikit-learn jieba tqdm jinja2 aiofiles python-multipart openpyxl

COPY code/ /app/code/

RUN mkdir -p /app/data/raw /app/data/processed /app/models /app/logs

EXPOSE 8001

CMD ["python", "app.py"]
