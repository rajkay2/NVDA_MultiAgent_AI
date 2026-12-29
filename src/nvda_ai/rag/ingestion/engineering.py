"""Build a versioned, local analytical snapshot without modifying Notebook 01."""

import hashlib
from pathlib import Path

import duckdb
import yaml

from . import fiscal

SCHEMAS = {
    "products": (
        "ticker VARCHAR, product VARCHAR PRIMARY KEY, product_type VARCHAR, available DATE, source VARCHAR",
        "available",
    ),
    "benchmarks": (
        "product VARCHAR, workload VARCHAR, precision VARCHAR, latency_ms DOUBLE CHECK(latency_ms>0), throughput_tokens_s DOUBLE CHECK(throughput_tokens_s>0), observed DATE, source VARCHAR",
        "observed",
    ),
    "shipment_volumes": (
        "product VARCHAR, units BIGINT CHECK(units>0), period_end DATE, classification VARCHAR CHECK(classification IN ('reported','estimated')), published DATE, source VARCHAR",
        "published",
    ),
    "customer_commitments": (
        "buyer VARCHAR, product VARCHAR, units BIGINT CHECK(units>0), announced DATE, delivery_by DATE, source VARCHAR",
        "announced",
    ),
}


def build(root: Path, *, demo=True) -> Path:
    """Keep each distinct input set in a separate DuckDB file."""
    root = root.resolve()
    base = root / ("cache/notebook01-demo" if demo else "data/processed")
    source = base / "research.duckdb"
    if not source.is_file():
        raise FileNotFoundError("Run Notebook 01 first in the matching mode")
    folder = root / ("data/samples/engineering" if demo else "data/raw/engineering")
    registry = root / "config/sources.yaml"
    sql = Path(__file__).with_suffix(".sql")
    archive = base / "engineering"
    archive.mkdir(exist_ok=True)
    digest = hashlib.sha256()
    for path in [
        source,
        registry,
        sql,
        Path(fiscal.__file__),
        folder / "fiscal_calendar.csv",
        Path(__file__),
        *(folder / f"{k}.csv" for k in SCHEMAS),
        *([folder / "quarters.csv"] if demo else []),
    ]:
        if path.exists():
            digest.update(path.name.encode())
            with path.open("rb") as f:
                digest.update(hashlib.file_digest(f, "sha256").digest())
    version = digest.hexdigest()
    target = archive / f"{version}.duckdb"
    if target.exists():
        return target
    config = yaml.safe_load(registry.read_text(encoding="utf-8"))
    with duckdb.connect() as db:
        db.execute("ATTACH '" + str(source).replace("'", "''") + "' AS upstream (READ_ONLY)")
        cutoff, synthetic = db.sql("SELECT cutoff,synthetic FROM upstream.snapshot").fetchone()
        if synthetic != demo:
            raise ValueError("Snapshot mode mismatch")
        for table in [
            "snapshot",
            "documents",
            "latest_facts",
            "issuers",
            "cloud_prices",
            "issues",
            "facts",
        ]:
            db.execute(f"CREATE TABLE {table} AS SELECT * FROM upstream.{table}")
        db.execute("DETACH upstream")
        if demo:
            db.execute(
                """INSERT INTO latest_facts BY NAME
                SELECT ticker,metric,'quarter' AS kind,period_start,period_end,filed,
                       amount,'USD' AS unit,accession,'demo' AS form,'Revenues' AS tag,
                       1 AS priority,'data/samples/engineering/quarters.csv' AS source_url
                FROM read_csv(?,header=true) WHERE period_end<=filed AND filed<=?""",
                [str(folder / "quarters.csv"), cutoff],
            )
        db.execute("CREATE TABLE metric_targets(metric VARCHAR, kind VARCHAR, target INTEGER)")
        for metric in config["metrics"]:
            targets = (
                [("instant", None)]
                if metric == "inventory"
                else [("annual", config["annual_years"]), ("quarter", 4 * config["detail_years"])]
            )
            for kind, count in targets:
                db.execute("INSERT INTO metric_targets VALUES (?,?,?)", [metric, kind, count])
        for name, (schema, when) in SCHEMAS.items():
            db.execute(f"CREATE TABLE {name} ({schema})")
            path = folder / f"{name}.csv"
            if path.exists():
                db.execute(
                    f"INSERT INTO {name} BY NAME SELECT * FROM read_csv(?,header=true) WHERE {when} <= ?",
                    [str(path), cutoff],
                )
                if db.sql(
                    f"SELECT count(*) FROM {name} WHERE source IS NULL OR product IS NULL"
                ).fetchone()[0]:
                    raise ValueError(f"Missing provenance in {name}")
        fiscal.configure(db, config, folder, cutoff)
        db.execute(sql.read_text(encoding="utf-8"))
        db.execute(
            "CREATE TABLE ingestion_history AS SELECT ? AS version, *, current_timestamp AS built_at FROM snapshot",
            [version],
        )
        db.sql("SELECT * FROM metric_coverage").fetchall()
        db.sql("SELECT * FROM trailing_twelve_months").fetchall()
        temp = target.with_suffix(".building")
        db.execute("ATTACH '" + str(temp).replace("'", "''") + "' AS output_db")
        db.execute("COPY FROM DATABASE memory TO output_db")
        db.execute("DETACH output_db")
        temp.replace(target)
    return target
