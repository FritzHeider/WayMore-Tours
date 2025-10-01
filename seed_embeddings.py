"""
seed_embeddings.py
===================

This script backfills the `embedding` column of the `kb_docs` table using
OpenAI embeddings. It reads rows from the table that have a NULL embedding
and writes back the generated embeddings in batches. Configuration is
provided via environment variables to avoid hard‐coding credentials.

Environment Variables
---------------------
SUPABASE_DB_URL
    The Postgres connection string pointing at your Supabase database.
    Example: ``postgresql://postgres:<password>@<host>:5432/postgres``

OPENAI_API_KEY
    Your OpenAI API key used to call the embeddings endpoint.

CITY_FILTER (optional)
    A case‐sensitive filter for the ``city`` column. Only rows matching
    this value will be embedded. Leave unset to embed all rows.

BATCH_SIZE (optional)
    Number of rows to embed per request. Defaults to 64. The OpenAI
    API supports up to 2048 tokens per request; adjust if you encounter
    rate or token limit issues.

MODEL (optional)
    Name of the embeddings model to use. Defaults to
    ``text-embedding-3-large`` which yields 1536‑dimension vectors.

DRY_RUN (optional)
    If set to any non-empty value, the script will print which rows
    would be embedded without actually updating the database.

Usage
-----
Run this script from your CLI after setting the necessary environment
variables. For example::

    pip install psycopg2-binary openai tenacity
    export SUPABASE_DB_URL="postgresql://postgres:password@db.supabase.co:5432/postgres"
    export OPENAI_API_KEY="sk-..."
    python seed_embeddings.py

The script logs progress to STDOUT. It uses exponential backoff via
``tenacity`` to handle transient API errors.
"""

import os
import sys
import logging
from typing import List

import psycopg2
from psycopg2.extras import execute_values

import openai
from tenacity import retry, wait_exponential, stop_after_attempt


# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def get_env_var(name: str, default: str = None) -> str:
    value = os.getenv(name, default)
    if value is None:
        logger.error(f"Environment variable {name} is not set")
        sys.exit(1)
    return value


def connect_db(url: str):
    try:
        conn = psycopg2.connect(url)
        conn.autocommit = True
        return conn
    except Exception as e:
        logger.exception("Could not connect to the database")
        sys.exit(1)


# Retry embeddings on transient failures
@retry(wait=wait_exponential(multiplier=1, min=1, max=30), stop=stop_after_attempt(5))
def get_embeddings(model: str, texts: List[str]) -> List[List[float]]:
    response = openai.embeddings.create(model=model, input=texts)
    return [d["embedding"] for d in response.data]


def fetch_rows(conn, city: str = None, batch_size: int = 64):
    with conn.cursor() as cur:
        if city:
            cur.execute(
                "SELECT id, body_md FROM kb_docs WHERE city = %s AND embedding IS NULL ORDER BY id LIMIT %s",
                (city, batch_size),
            )
        else:
            cur.execute(
                "SELECT id, body_md FROM kb_docs WHERE embedding IS NULL ORDER BY id LIMIT %s",
                (batch_size,),
            )
        return cur.fetchall()


def update_embeddings(conn, rows: List[tuple], embeddings: List[List[float]], dry_run: bool = False):
    if dry_run:
        for (row_id, _), emb in zip(rows, embeddings):
            logger.info(f"DRY RUN: would update id={row_id} with embedding of length {len(emb)}")
        return
    with conn.cursor() as cur:
        execute_values(
            cur,
            "UPDATE kb_docs SET embedding = data.embedding FROM (VALUES %s) AS data(id, embedding) WHERE kb_docs.id = data.id",
            [(row_id, emb) for (row_id, _), emb in zip(rows, embeddings)],
        )


def main():
    # Read configuration
    db_url = get_env_var("SUPABASE_DB_URL")
    openai_api_key = get_env_var("OPENAI_API_KEY")
    openai.api_key = openai_api_key
    city_filter = os.getenv("CITY_FILTER")
    batch_size = int(os.getenv("BATCH_SIZE", "64"))
    model = os.getenv("MODEL", "text-embedding-3-large")
    dry_run = bool(os.getenv("DRY_RUN"))

    conn = connect_db(db_url)

    total_updated = 0
    while True:
        rows = fetch_rows(conn, city_filter, batch_size)
        if not rows:
            break
        texts = [body for _, body in rows]
        try:
            embeddings = get_embeddings(model, texts)
        except Exception as e:
            logger.exception("Error fetching embeddings; stopping early")
            break
        update_embeddings(conn, rows, embeddings, dry_run)
        total_updated += len(rows)
        logger.info(f"Updated {len(rows)} rows; cumulative total {total_updated}")
    logger.info(f"DONE. Total embedded: {total_updated}")


if __name__ == "__main__":
    main()