from pathlib import Path
import duckdb

QUERY_TITLES = [
    "1. SLA Breach Impact on CSAT & Revenue at Risk",
    "2. Cohort Repeat Rate: First Order On-Time vs. Late",
    "3. Worst 15 High-Volume Sellers by SLA Breach Rate",
    "4. Freight-to-GMV Drag & SLA Performance by Top 12 Categories",
]


def load_queries(sql_path: Path = Path("sql/01_business_queries.sql")) -> list[str]:
    """Split semicolon-delimited analytical SQL queries from file."""
    raw = sql_path.read_text(encoding="utf-8")
    return [stmt.strip() for stmt in raw.split(";") if stmt.strip()]


def run_all_queries(
    db_path: Path = Path("data/processed/marketplace.duckdb"),
    sql_path: Path = Path("sql/01_business_queries.sql"),
) -> list[tuple[str, object]]:
    """Execute all analytical queries against DuckDB and return labeled DataFrames."""
    queries = load_queries(sql_path)
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        results = []
        for idx, stmt in enumerate(queries):
            title = QUERY_TITLES[idx] if idx < len(QUERY_TITLES) else f"Query {idx + 1}"
            df = con.execute(stmt).df()
            results.append((title, df))
        return results
    finally:
        con.close()


if __name__ == "__main__":
    for title, frame in run_all_queries():
        print(f"\n=== {title} ===")
        print(frame.to_string(index=False))
