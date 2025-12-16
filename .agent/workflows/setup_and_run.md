---
description: Setup and run the DocuMind ingestion project
---
# DocuMind Setup and Run Workflow

This workflow guides you through setting up the environment and running the ingestion pipeline.

## Prerequisites
- Python 3.10+
- Qdrant (running locally on port 6333)
- Azure OpenAI credentials (configured in .env)

## 1. Install Dependencies
Install the required Python packages.

```bash
# // turbo
pip install -r requirements.txt
```

## 2. Verify Environment
Ensure the .env file is configured correctly.

```bash
# // turbo
cat .env
```

## 3. Run Ingestion
To ingest documents from a directory, run:

```bash
python main.py /path/to/your/documents
```

Example:
```bash
python main.py ./data
```

## 4. Check Statistics
To see ingestion statistics:

```bash
python main.py --stats
```
