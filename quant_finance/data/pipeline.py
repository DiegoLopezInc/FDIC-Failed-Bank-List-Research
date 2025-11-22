"""
Modular Data Pipeline Architecture
Flexible pipeline system for integrating multiple data sources.

Supports:
- FRED economic data
- Market data feeds
- Alternative data sources
- Custom data transformations
- Caching and persistence
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import json
import os
from pathlib import Path


@dataclass
class DataSource:
    """Configuration for a data source."""
    source_id: str
    source_type: str  # 'fred', 'market', 'csv', 'api', 'custom'
    config: Dict[str, Any] = field(default_factory=dict)
    enabled: bool = True
    cache_ttl: int = 3600  # Cache time-to-live in seconds


@dataclass
class PipelineConfig:
    """Configuration for data pipeline."""
    sources: List[DataSource]
    cache_dir: str = "./cache"
    parallel_fetch: bool = True
    retry_attempts: int = 3
    timeout: int = 30


class DataProvider(ABC):
    """Base class for data providers."""

    @abstractmethod
    def fetch(self, query: Dict[str, Any]) -> pd.DataFrame:
        """Fetch data based on query parameters."""
        pass

    @abstractmethod
    def validate(self, data: pd.DataFrame) -> bool:
        """Validate fetched data."""
        pass


class FREDProvider(DataProvider):
    """Provider for FRED economic data."""

    def __init__(self, fred_client):
        """Initialize with FRED client."""
        self.client = fred_client

    def fetch(self, query: Dict[str, Any]) -> pd.DataFrame:
        """
        Fetch FRED data.

        Query format:
        {
            'series_ids': ['DFF', 'SP500'],
            'start_date': '2020-01-01',
            'end_date': '2024-01-01'
        }
        """
        series_ids = query.get('series_ids', [])
        start_date = query.get('start_date')
        end_date = query.get('end_date')

        if not series_ids:
            return pd.DataFrame()

        return self.client.get_multiple_series(
            series_ids,
            start_date=start_date,
            end_date=end_date
        )

    def validate(self, data: pd.DataFrame) -> bool:
        """Validate FRED data."""
        if data.empty:
            return False

        # Check for reasonable data
        if data.isnull().all().any():
            return False

        return True


class CSVProvider(DataProvider):
    """Provider for CSV file data."""

    def __init__(self, base_path: str = "."):
        """Initialize with base path for CSV files."""
        self.base_path = Path(base_path)

    def fetch(self, query: Dict[str, Any]) -> pd.DataFrame:
        """
        Fetch data from CSV file.

        Query format:
        {
            'file_path': 'data.csv',
            'date_column': 'Date',
            'parse_dates': True
        }
        """
        file_path = query.get('file_path')
        if not file_path:
            return pd.DataFrame()

        full_path = self.base_path / file_path

        try:
            df = pd.read_csv(
                full_path,
                parse_dates=[query.get('date_column')] if query.get('parse_dates') else None
            )

            if query.get('date_column'):
                df = df.set_index(query['date_column'])

            return df

        except Exception as e:
            print(f"Error loading CSV {full_path}: {e}")
            return pd.DataFrame()

    def validate(self, data: pd.DataFrame) -> bool:
        """Validate CSV data."""
        return not data.empty


class CustomProvider(DataProvider):
    """Provider for custom data sources."""

    def __init__(self, fetch_fn: Callable, validate_fn: Optional[Callable] = None):
        """
        Initialize with custom functions.

        Args:
            fetch_fn: Function that takes query dict and returns DataFrame
            validate_fn: Optional validation function
        """
        self.fetch_fn = fetch_fn
        self.validate_fn = validate_fn or (lambda x: not x.empty)

    def fetch(self, query: Dict[str, Any]) -> pd.DataFrame:
        """Fetch using custom function."""
        return self.fetch_fn(query)

    def validate(self, data: pd.DataFrame) -> bool:
        """Validate using custom function."""
        return self.validate_fn(data)


class DataCache:
    """Simple file-based cache for data."""

    def __init__(self, cache_dir: str = "./cache"):
        """Initialize cache with directory."""
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _get_cache_key(self, source_id: str, query: Dict) -> str:
        """Generate cache key from source and query."""
        query_str = json.dumps(query, sort_keys=True)
        import hashlib
        hash_obj = hashlib.md5(query_str.encode())
        return f"{source_id}_{hash_obj.hexdigest()}"

    def get(self, source_id: str, query: Dict, ttl: int) -> Optional[pd.DataFrame]:
        """
        Get data from cache if available and not expired.

        Args:
            source_id: Data source identifier
            query: Query parameters
            ttl: Time-to-live in seconds

        Returns:
            Cached DataFrame or None
        """
        cache_key = self._get_cache_key(source_id, query)
        cache_file = self.cache_dir / f"{cache_key}.parquet"
        meta_file = self.cache_dir / f"{cache_key}.meta.json"

        if not cache_file.exists() or not meta_file.exists():
            return None

        # Check expiration
        with open(meta_file, 'r') as f:
            meta = json.load(f)

        cached_time = datetime.fromisoformat(meta['timestamp'])
        if datetime.now() - cached_time > timedelta(seconds=ttl):
            return None  # Expired

        # Load from cache
        try:
            return pd.read_parquet(cache_file)
        except Exception as e:
            print(f"Error loading from cache: {e}")
            return None

    def set(self, source_id: str, query: Dict, data: pd.DataFrame) -> None:
        """
        Store data in cache.

        Args:
            source_id: Data source identifier
            query: Query parameters
            data: DataFrame to cache
        """
        cache_key = self._get_cache_key(source_id, query)
        cache_file = self.cache_dir / f"{cache_key}.parquet"
        meta_file = self.cache_dir / f"{cache_key}.meta.json"

        # Save data
        try:
            data.to_parquet(cache_file)

            # Save metadata
            meta = {
                'source_id': source_id,
                'timestamp': datetime.now().isoformat(),
                'query': query,
                'shape': list(data.shape)
            }

            with open(meta_file, 'w') as f:
                json.dump(meta, f, indent=2)

        except Exception as e:
            print(f"Error saving to cache: {e}")


class DataPipeline:
    """
    Modular data pipeline for quantitative research.

    Orchestrates data fetching from multiple sources with caching and validation.
    """

    def __init__(self, config: PipelineConfig):
        """
        Initialize pipeline with configuration.

        Args:
            config: PipelineConfig object
        """
        self.config = config
        self.providers: Dict[str, DataProvider] = {}
        self.cache = DataCache(config.cache_dir)
        self.fetch_history: List[Dict] = []

    def register_provider(self, source_id: str, provider: DataProvider) -> None:
        """
        Register a data provider.

        Args:
            source_id: Identifier for this data source
            provider: DataProvider instance
        """
        self.providers[source_id] = provider

    def fetch(self,
             source_id: str,
             query: Dict[str, Any],
             use_cache: bool = True) -> pd.DataFrame:
        """
        Fetch data from a source.

        Args:
            source_id: Data source identifier
            query: Query parameters
            use_cache: Whether to use caching

        Returns:
            DataFrame with requested data
        """
        # Find source config
        source_config = None
        for source in self.config.sources:
            if source.source_id == source_id:
                source_config = source
                break

        if not source_config or not source_config.enabled:
            print(f"Source {source_id} not found or disabled")
            return pd.DataFrame()

        # Check cache first
        if use_cache:
            cached_data = self.cache.get(source_id, query, source_config.cache_ttl)
            if cached_data is not None:
                print(f"Using cached data for {source_id}")
                return cached_data

        # Fetch from provider
        if source_id not in self.providers:
            print(f"No provider registered for {source_id}")
            return pd.DataFrame()

        provider = self.providers[source_id]

        try:
            data = provider.fetch(query)

            # Validate
            if not provider.validate(data):
                print(f"Validation failed for {source_id}")
                return pd.DataFrame()

            # Cache if successful
            if use_cache and not data.empty:
                self.cache.set(source_id, query, data)

            # Record fetch
            self.fetch_history.append({
                'timestamp': datetime.now().isoformat(),
                'source_id': source_id,
                'query': query,
                'rows': len(data),
                'cached': False
            })

            return data

        except Exception as e:
            print(f"Error fetching from {source_id}: {e}")
            return pd.DataFrame()

    def fetch_multiple(self,
                      queries: List[tuple[str, Dict]],
                      use_cache: bool = True) -> Dict[str, pd.DataFrame]:
        """
        Fetch from multiple sources.

        Args:
            queries: List of (source_id, query) tuples
            use_cache: Whether to use caching

        Returns:
            Dictionary mapping source_id to DataFrame
        """
        results = {}

        for source_id, query in queries:
            data = self.fetch(source_id, query, use_cache=use_cache)
            results[source_id] = data

        return results

    def transform(self,
                 data: pd.DataFrame,
                 transformations: List[str]) -> pd.DataFrame:
        """
        Apply transformations to data.

        Args:
            data: Input DataFrame
            transformations: List of transformation names

        Returns:
            Transformed DataFrame
        """
        result = data.copy()

        for transform in transformations:
            if transform == 'forward_fill':
                result = result.fillna(method='ffill')
            elif transform == 'log_returns':
                result = np.log(result / result.shift(1))
            elif transform == 'normalize':
                result = (result - result.mean()) / result.std()
            elif transform == 'detrend':
                # Simple linear detrend
                from scipy.signal import detrend as scipy_detrend
                for col in result.columns:
                    result[col] = scipy_detrend(result[col])

        return result

    def get_fetch_stats(self) -> Dict:
        """Get statistics about pipeline usage."""
        if not self.fetch_history:
            return {}

        return {
            'total_fetches': len(self.fetch_history),
            'sources_used': len(set(f['source_id'] for f in self.fetch_history)),
            'total_rows': sum(f['rows'] for f in self.fetch_history),
            'cache_hits': sum(1 for f in self.fetch_history if f.get('cached')),
        }


class PipelineBuilder:
    """Builder for creating data pipelines."""

    def __init__(self):
        """Initialize builder."""
        self.sources = []
        self.cache_dir = "./cache"

    def add_fred_source(self,
                       source_id: str = "fred",
                       cache_ttl: int = 3600) -> 'PipelineBuilder':
        """Add FRED data source."""
        self.sources.append(DataSource(
            source_id=source_id,
            source_type='fred',
            cache_ttl=cache_ttl
        ))
        return self

    def add_csv_source(self,
                      source_id: str,
                      file_path: str,
                      cache_ttl: int = 86400) -> 'PipelineBuilder':
        """Add CSV data source."""
        self.sources.append(DataSource(
            source_id=source_id,
            source_type='csv',
            config={'file_path': file_path},
            cache_ttl=cache_ttl
        ))
        return self

    def add_custom_source(self,
                         source_id: str,
                         cache_ttl: int = 3600) -> 'PipelineBuilder':
        """Add custom data source."""
        self.sources.append(DataSource(
            source_id=source_id,
            source_type='custom',
            cache_ttl=cache_ttl
        ))
        return self

    def set_cache_dir(self, cache_dir: str) -> 'PipelineBuilder':
        """Set cache directory."""
        self.cache_dir = cache_dir
        return self

    def build(self) -> DataPipeline:
        """Build the pipeline."""
        config = PipelineConfig(
            sources=self.sources,
            cache_dir=self.cache_dir
        )

        return DataPipeline(config)


if __name__ == "__main__":
    print("=" * 60)
    print("Data Pipeline Example")
    print("=" * 60)

    # Build pipeline
    builder = PipelineBuilder()
    pipeline = (builder
                .add_fred_source()
                .add_csv_source('fdic', 'bank_failures.csv')
                .set_cache_dir('./cache')
                .build())

    print("\nPipeline created with sources:")
    for source in pipeline.config.sources:
        print(f"  - {source.source_id} ({source.source_type})")

    # Register CSV provider
    csv_provider = CSVProvider()
    pipeline.register_provider('fdic', csv_provider)

    # Fetch data
    print("\nFetching FDIC data...")
    data = pipeline.fetch('fdic', {
        'file_path': 'bank_failures.csv',
        'date_column': 'Closing Date',
        'parse_dates': True
    })

    if not data.empty:
        print(f"Fetched {len(data)} rows")
        print(f"\nColumns: {list(data.columns)}")

    # Pipeline stats
    print("\nPipeline Stats:")
    stats = pipeline.get_fetch_stats()
    for key, value in stats.items():
        print(f"  {key}: {value}")
