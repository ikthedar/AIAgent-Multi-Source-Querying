from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from llama_index.core.tools import FunctionTool
from llama_index.experimental.query_engine import PandasQueryEngine

logger = logging.getLogger(__name__)


class CSVQueryManager:
    """Loads CSV datasets and creates Pandas-backed query engines for agent use."""

    def __init__(
        self,
        data_dir: str | Path = "data",
        verbose: bool = False,
        synthesize_response: bool = True,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.verbose = verbose
        self.synthesize_response = synthesize_response
        self._dataframes: Dict[str, pd.DataFrame] = {}
        self._engines: Dict[str, PandasQueryEngine] = {}

    def discover_csv_files(self) -> List[Path]:
        """Return all .csv files in the configured data directory."""
        if not self.data_dir.exists() or not self.data_dir.is_dir():
            logger.warning("Data directory does not exist: %s", self.data_dir)
            return []
        return sorted(self.data_dir.glob("*.csv"))

    def load_all(self) -> Dict[str, PandasQueryEngine]:
        """Load every CSV file in `data_dir` and initialize its query engine."""
        csv_files = self.discover_csv_files()
        for csv_path in csv_files:
            dataset_name = csv_path.stem
            try:
                df = pd.read_csv(csv_path)
                self._dataframes[dataset_name] = df
                self._engines[dataset_name] = PandasQueryEngine(
                    df=df,
                    verbose=self.verbose,
                    synthesize_response=self.synthesize_response,
                )
                logger.info(
                    "Loaded CSV '%s' (%d rows, %d columns)",
                    dataset_name,
                    len(df),
                    len(df.columns),
                )
            except Exception as exc:
                logger.error("Failed to load CSV '%s': %s", csv_path, exc)
        return self._engines

    def list_datasets(self) -> List[str]:
        """Return names of loaded CSV datasets."""
        return list(self._engines.keys())

    def get_schema_summary(self, dataset_name: Optional[str] = None) -> str:
        """Return column names and dtypes to help the agent pick the right CSV."""
        targets = [dataset_name] if dataset_name else self.list_datasets()
        if not targets:
            return "No CSV datasets loaded."

        sections: List[str] = []
        for name in targets:
            df = self._dataframes.get(name)
            if df is None:
                sections.append(f"Dataset '{name}': not found.")
                continue
            cols = ", ".join(f"{col} ({dtype})" for col, dtype in df.dtypes.items())
            sections.append(f"Dataset '{name}' [{len(df)} rows]: {cols}")
        return "\n".join(sections)

    def query(self, dataset_name: str, question: str) -> str:
        """Run a natural-language analytical query against a specific CSV dataset."""
        if not self._engines:
            self.load_all()

        engine = self._engines.get(dataset_name)
        if engine is None:
            available = ", ".join(self.list_datasets()) or "none"
            return (
                f"Dataset '{dataset_name}' was not found. "
                f"Available CSV datasets: {available}."
            )

        response = engine.query(question)
        return str(response)

    def as_tools(self) -> List[FunctionTool]:
        """Expose CSV inspection and querying as LlamaIndex FunctionTools."""
        if not self._engines:
            self.load_all()

        def query_csv_data(dataset_name: str, question: str) -> str:
            """Query a structured CSV dataset using natural language for aggregations,
            filtering, sorting, or numerical comparisons.
            """
            return self.query(dataset_name=dataset_name, question=question)

        def list_csv_schemas() -> str:
            """List available CSV dataset names, row counts, and column schemas."""
            return self.get_schema_summary()

        return [
            FunctionTool.from_defaults(
                fn=query_csv_data,
                name="query_csv_data",
                description=(
                    "Query a structured CSV dataset by passing `dataset_name` "
                    "(filename without .csv) and `question`."
                ),
            ),
            FunctionTool.from_defaults(
                fn=list_csv_schemas,
                name="list_csv_schemas",
                description=(
                    "Inspect available CSV datasets and their column names and types "
                    "before running a structured query."
                ),
            ),
        ]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    manager = CSVQueryManager(data_dir="data", verbose=True)
    engines = manager.load_all()
    print("Available datasets:", list(engines.keys()))
    print(manager.get_schema_summary())
