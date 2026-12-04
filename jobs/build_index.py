import argparse
import os
import time
from pathlib import Path

import pandas as pd
from pyspark.sql import SparkSession

from mlops_longterm_stock_prediction.rag.config import index_sha, load_rag_config
from mlops_longterm_stock_prediction.rag.corpus import (
    build_documents,
    check_corpus,
    download_filing,
    html_to_text,
    latest_filing,
)
from mlops_longterm_stock_prediction.rag.embedding import embed
from mlops_longterm_stock_prediction.rag.index import build_chunk_table, write_snapshot
from mlops_longterm_stock_prediction.universe import load_universe

# The Xet transfer of the HuggingFace hub hung on model download; plain HTTPS works.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

SEC_REQUEST_PAUSE_SECONDS = 0.2
SNAPSHOT_NAME = "chunks.parquet"

RETENTION = """TBLPROPERTIES (
  'delta.deletedFileRetentionDuration' = 'interval 365 days',
  'delta.logRetentionDuration' = 'interval 365 days'
)"""

SECTIONS_DDL = """
CREATE TABLE IF NOT EXISTS {table} (
  doc_id STRING, ticker STRING, cik STRING, section STRING, fiscal_year STRING,
  accession STRING, filing_date DATE, report_date DATE, url STRING,
  text STRING, n_words INT, index_sha STRING
) {retention}"""

CHUNKS_DDL = """
CREATE TABLE IF NOT EXISTS {table} (
  chunk_id STRING, doc_id STRING, ticker STRING, section STRING, chunk_index INT,
  start_char INT, end_char INT, text STRING, n_words INT,
  accession STRING, fiscal_year STRING, filing_date DATE,
  embedding ARRAY<FLOAT>, index_sha STRING
) {retention}"""


def fetch_corpus(config: dict, raw_dir: Path, user_agent: str) -> list[dict]:
    settings = config["index"]
    ciks = load_universe().set_index("ticker")["cik"]
    documents = []
    for ticker in settings["tickers"]:
        filing = latest_filing(ticker, ciks[ticker], user_agent, settings["form"])
        path = raw_dir / ticker / f"{filing.accession}.htm"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(download_filing(filing, user_agent))
            time.sleep(SEC_REQUEST_PAUSE_SECONDS)
        found = build_documents(filing, html_to_text(path.read_bytes()), settings)
        print(
            f"{ticker}: {filing.accession} filed {filing.filing_date}, "
            + ", ".join(f"Item {d['section']} {d['n_words']} words" for d in found)
        )
        documents.extend(found)
        time.sleep(SEC_REQUEST_PAUSE_SECONDS)
    return documents


def overwrite(spark, frame: pd.DataFrame, table: str, ddl: str) -> int:
    spark.sql(ddl.format(table=table, retention=RETENTION))
    schema = spark.table(table).schema
    for field in schema:
        if field.dataType.typeName() == "date":
            frame[field.name] = pd.to_datetime(frame[field.name]).dt.date
    batch = spark.createDataFrame(frame[schema.fieldNames()], schema=schema)
    batch.write.mode("overwrite").saveAsTable(table)
    return spark.sql(f"DESCRIBE HISTORY {table} LIMIT 1").first()["version"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", required=True)
    parser.add_argument("--silver", required=True)
    parser.add_argument("--gold", required=True)
    parser.add_argument("--rag-dir", required=True)
    parser.add_argument("--sec-user-agent", required=True)
    args = parser.parse_args()

    config = load_rag_config()
    settings = config["index"]
    sha = index_sha(config)

    documents = fetch_corpus(
        config, Path(args.raw_dir) / "filings_text", args.sec_user_agent
    )
    check_corpus(documents, settings)

    chunks = build_chunk_table(documents, config)
    started = time.perf_counter()
    vectors = embed(chunks["text"].tolist(), settings["embedding_model"])
    print(
        f"embedded {len(chunks)} chunks with {settings['embedding_model']} "
        f"in {time.perf_counter() - started:.0f}s"
    )
    chunks["embedding"] = [v.tolist() for v in vectors]

    spark = SparkSession.builder.getOrCreate()
    sections = pd.DataFrame(documents).assign(index_sha=sha)
    sections_table = f"{args.silver}.filing_sections"
    chunks_table = f"{args.gold}.filing_chunks"
    sections_version = overwrite(spark, sections, sections_table, SECTIONS_DDL)
    chunks_version = overwrite(spark, chunks.copy(), chunks_table, CHUNKS_DDL)

    snapshot = Path(args.rag_dir) / SNAPSHOT_NAME
    write_snapshot(
        chunks.assign(
            chunks_table=chunks_table, chunks_table_version=int(chunks_version)
        ),
        snapshot,
    )

    print(f"documents: {len(documents)}")
    print(f"chunks: {len(chunks)}")
    print(f"index_sha: {sha}")
    print(f"{sections_table}@v{sections_version}, {chunks_table}@v{chunks_version}")
    print(f"snapshot: {snapshot}")


if __name__ == "__main__":
    main()
