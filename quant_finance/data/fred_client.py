"""
FRED API Client
Fetches economic data from the Federal Reserve Economic Data (FRED) API.

Documentation: https://fred.stlouisfed.org/docs/api/fred/
"""

import requests
import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Union
from datetime import datetime, timedelta
from dataclasses import dataclass
import json
import os


@dataclass
class FREDSeries:
    """Represents a FRED economic time series."""
    series_id: str
    title: str
    units: str
    frequency: str
    last_updated: str
    data: Optional[pd.DataFrame] = None


class FREDClient:
    """
    Client for interacting with the FRED API.

    Requires FRED API key (free from https://fred.stlouisfed.org/docs/api/api_key.html)
    Set environment variable: FRED_API_KEY
    """

    BASE_URL = "https://api.stlouisfed.org/fred"

    # Common economic indicators for quantitative research
    COMMON_SERIES = {
        # Interest Rates
        'FED_FUNDS': 'DFF',  # Effective Federal Funds Rate
        'TREASURY_10Y': 'DGS10',  # 10-Year Treasury Constant Maturity Rate
        'TREASURY_2Y': 'DGS2',  # 2-Year Treasury Constant Maturity Rate
        'TREASURY_3M': 'DTB3',  # 3-Month Treasury Bill

        # Market Indices
        'SP500': 'SP500',  # S&P 500 Index
        'VIX': 'VIXCLS',  # CBOE Volatility Index

        # Inflation
        'CPI': 'CPIAUCSL',  # Consumer Price Index
        'CORE_CPI': 'CPILFESL',  # Core CPI (ex food & energy)
        'PCE': 'PCE',  # Personal Consumption Expenditures
        'INFLATION_EXPECTATIONS': 'T5YIE',  # 5-Year Breakeven Inflation Rate

        # Economic Activity
        'GDP': 'GDP',  # Gross Domestic Product
        'UNEMPLOYMENT': 'UNRATE',  # Unemployment Rate
        'PAYROLLS': 'PAYEMS',  # Nonfarm Payrolls
        'RETAIL_SALES': 'RSXFS',  # Retail Sales
        'INDUSTRIAL_PRODUCTION': 'INDPRO',  # Industrial Production Index
        'CAPACITY_UTILIZATION': 'TCU',  # Capacity Utilization

        # Money Supply
        'M2': 'M2SL',  # M2 Money Stock
        'MONETARY_BASE': 'BOGMBASE',  # Monetary Base

        # Credit & Banking
        'CORPORATE_SPREADS': 'BAMLC0A0CM',  # Corporate Bond Spreads
        'BANK_CREDIT': 'TOTBKCR',  # Total Bank Credit
        'CONSUMER_CREDIT': 'TOTALSL',  # Total Consumer Credit

        # Housing
        'HOUSING_STARTS': 'HOUST',  # Housing Starts
        'HOME_PRICES': 'CSUSHPISA',  # Case-Shiller Home Price Index

        # International
        'DOLLAR_INDEX': 'DTWEXBGS',  # Trade Weighted US Dollar Index
        'OIL_PRICE': 'DCOILWTICO',  # Crude Oil Prices (WTI)
        'GOLD_PRICE': 'GOLDAMGBD228NLBM',  # Gold Prices
    }

    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize FRED client.

        Args:
            api_key: FRED API key (if None, reads from FRED_API_KEY env variable)
        """
        self.api_key = api_key or os.getenv('FRED_API_KEY')
        if not self.api_key:
            print("WARNING: No FRED API key provided. Set FRED_API_KEY environment variable.")
            print("Get a free API key from: https://fred.stlouisfed.org/docs/api/api_key.html")

    def _make_request(self, endpoint: str, params: Dict) -> Dict:
        """Make API request to FRED."""
        params['api_key'] = self.api_key
        params['file_type'] = 'json'

        url = f"{self.BASE_URL}/{endpoint}"
        response = requests.get(url, params=params)

        if response.status_code != 200:
            raise Exception(f"FRED API error: {response.status_code} - {response.text}")

        return response.json()

    def get_series(self,
                   series_id: str,
                   start_date: Optional[str] = None,
                   end_date: Optional[str] = None) -> FREDSeries:
        """
        Fetch a time series from FRED.

        Args:
            series_id: FRED series identifier (e.g., 'DFF', 'SP500')
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format

        Returns:
            FREDSeries object with metadata and data
        """
        # Get series info
        info = self._make_request('series', {'series_id': series_id})

        # Get series observations
        params = {'series_id': series_id}
        if start_date:
            params['observation_start'] = start_date
        if end_date:
            params['observation_end'] = end_date

        obs_response = self._make_request('series/observations', params)

        # Convert to DataFrame
        observations = obs_response['observations']
        df = pd.DataFrame(observations)

        # Clean data
        df['date'] = pd.to_datetime(df['date'])
        df['value'] = pd.to_numeric(df['value'], errors='coerce')
        df = df[['date', 'value']].set_index('date')
        df = df.dropna()

        series_info = info['seriess'][0]

        return FREDSeries(
            series_id=series_id,
            title=series_info.get('title', ''),
            units=series_info.get('units', ''),
            frequency=series_info.get('frequency', ''),
            last_updated=series_info.get('last_updated', ''),
            data=df
        )

    def get_multiple_series(self,
                           series_ids: List[str],
                           start_date: Optional[str] = None,
                           end_date: Optional[str] = None,
                           align: str = 'outer') -> pd.DataFrame:
        """
        Fetch multiple series and combine into single DataFrame.

        Args:
            series_ids: List of FRED series identifiers
            start_date: Start date in 'YYYY-MM-DD' format
            end_date: End date in 'YYYY-MM-DD' format
            align: How to align series ('outer', 'inner')

        Returns:
            DataFrame with all series (columns=series_ids, index=date)
        """
        series_data = {}

        for sid in series_ids:
            try:
                series = self.get_series(sid, start_date, end_date)
                series_data[sid] = series.data['value']
            except Exception as e:
                print(f"Warning: Could not fetch {sid}: {e}")

        if not series_data:
            return pd.DataFrame()

        df = pd.DataFrame(series_data)
        return df

    def search_series(self, search_text: str, limit: int = 10) -> List[Dict]:
        """
        Search for FRED series by keyword.

        Args:
            search_text: Search query
            limit: Maximum number of results

        Returns:
            List of series metadata dictionaries
        """
        params = {
            'search_text': search_text,
            'limit': limit
        }

        response = self._make_request('series/search', params)
        return response.get('seriess', [])

    def get_series_info(self, series_id: str) -> Dict:
        """Get metadata for a specific series."""
        response = self._make_request('series', {'series_id': series_id})
        return response['seriess'][0]

    def calculate_returns(self,
                         series: pd.DataFrame,
                         method: str = 'log') -> pd.DataFrame:
        """
        Calculate returns from price/level series.

        Args:
            series: DataFrame with price/level data
            method: 'log' for log returns, 'simple' for simple returns

        Returns:
            DataFrame with returns
        """
        if method == 'log':
            return np.log(series / series.shift(1))
        elif method == 'simple':
            return series.pct_change()
        else:
            raise ValueError("method must be 'log' or 'simple'")

    def get_recession_dates(self) -> pd.DataFrame:
        """
        Get US recession indicator dates from FRED.

        Returns:
            DataFrame with recession periods
        """
        return self.get_series('USREC').data


class FREDDataPipeline:
    """
    Data pipeline for economic research using FRED data.

    Provides curated datasets for quantitative analysis.
    """

    def __init__(self, fred_client: FREDClient):
        """Initialize pipeline with FRED client."""
        self.client = fred_client

    def get_macro_dashboard(self,
                           start_date: Optional[str] = None,
                           end_date: Optional[str] = None) -> pd.DataFrame:
        """
        Get comprehensive macro dashboard with key indicators.

        Includes:
        - Interest rates (Fed Funds, 10Y Treasury)
        - Inflation (CPI, inflation expectations)
        - Economic activity (GDP growth, unemployment)
        - Markets (S&P 500, VIX)
        """
        indicators = [
            'DFF',  # Fed Funds
            'DGS10',  # 10Y Treasury
            'CPIAUCSL',  # CPI
            'T5YIE',  # Inflation expectations
            'UNRATE',  # Unemployment
            'SP500',  # S&P 500
            'VIXCLS',  # VIX
        ]

        return self.client.get_multiple_series(indicators, start_date, end_date)

    def get_yield_curve(self,
                       start_date: Optional[str] = None,
                       end_date: Optional[str] = None) -> pd.DataFrame:
        """
        Get Treasury yield curve data.

        Returns:
            DataFrame with yields across maturities
        """
        yields = {
            '3M': 'DTB3',
            '6M': 'DTB6',
            '1Y': 'DGS1',
            '2Y': 'DGS2',
            '5Y': 'DGS5',
            '10Y': 'DGS10',
            '30Y': 'DGS30',
        }

        return self.client.get_multiple_series(list(yields.values()), start_date, end_date)

    def get_risk_indicators(self,
                           start_date: Optional[str] = None,
                           end_date: Optional[str] = None) -> pd.DataFrame:
        """
        Get financial risk indicators.

        Includes credit spreads, volatility, liquidity measures.
        """
        risk_series = [
            'VIXCLS',  # VIX
            'BAMLC0A0CM',  # Corporate spreads
            'T10Y3M',  # Term spread (10Y - 3M)
            'T10Y2Y',  # Term spread (10Y - 2Y)
        ]

        return self.client.get_multiple_series(risk_series, start_date, end_date)


if __name__ == "__main__":
    # Example usage
    print("=" * 60)
    print("FRED API Client Example")
    print("=" * 60)

    client = FREDClient()

    # Check if API key is available
    if not client.api_key:
        print("\nTo use this client, get a free FRED API key:")
        print("1. Visit: https://fred.stlouisfed.org/docs/api/api_key.html")
        print("2. Set environment variable: export FRED_API_KEY='your_key_here'")
        print("\nExample usage with API key:")
        print("  client = FREDClient(api_key='your_key')")
        print("  sp500 = client.get_series('SP500', start_date='2020-01-01')")
        print("  print(sp500.data.head())")
    else:
        # Demonstrate functionality
        print("\nFetching S&P 500 data...")
        sp500 = client.get_series('SP500', start_date='2020-01-01')
        print(f"\nSeries: {sp500.title}")
        print(f"Frequency: {sp500.frequency}")
        print(f"\nRecent data:")
        print(sp500.data.tail())

        print("\nSearching for 'inflation' series...")
        results = client.search_series('inflation', limit=5)
        for r in results:
            print(f"  {r['id']}: {r['title']}")
