FROM python:3.13-slim
# libgomp: used by scikit-learn
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /srv
COPY requirements.txt .
COPY 3-payments-ledger-api/requirements.txt 3-payments-ledger-api/
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV MPLCONFIGDIR=/tmp
USER nobody
CMD ["uvicorn", "server:app", "--app-dir", "web", "--host", "0.0.0.0", "--port", "8000"]
