"""
Price Analyzer module for apartment price analysis.

Provides:
- Price trend analysis by year
- Regional price comparison
- Price per square meter calculation
- Price distribution analysis
"""

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd


@dataclass
class PriceTrend:
    """Container for price trend data."""

    year: int
    average_price: float
    min_price: float
    max_price: float
    median_price: float
    count: int


@dataclass
class RegionalPrice:
    """Container for regional price comparison."""

    region: str
    average_price: float
    average_price_per_sqm: float
    count: int


class PriceAnalyzer:
    """
    Analyzer for apartment price data.

    Provides methods for:
    - Trend analysis over time
    - Regional price comparisons
    - Price per square meter calculations
    - Statistical analysis of prices
    """

    def __init__(self, documents: Optional[list[dict]] = None):
        """
        Initialize PriceAnalyzer.

        Args:
            documents: Optional list of document dictionaries with price data
        """
        self._documents = documents or []
        self._df: Optional[pd.DataFrame] = None

    def set_documents(self, documents: list[dict]) -> None:
        """Set documents for analysis."""
        self._documents = documents
        self._df = None  # Reset cached DataFrame

    def _get_dataframe(self) -> pd.DataFrame:
        """Convert documents to DataFrame with price columns."""
        if self._df is not None:
            return self._df

        if not self._documents:
            return pd.DataFrame()

        rows = []
        for doc in self._documents:
            metadata = doc.get("metadata", {})

            # Extract price information
            price = self._extract_price(doc)
            area = self._extract_area(doc)

            row = {
                "year": doc.get("year") or metadata.get("year"),
                "region": doc.get("region") or metadata.get("region"),
                "district": doc.get("district") or metadata.get("district"),
                "complex_name": doc.get("complex_name") or metadata.get("complex_name"),
                "price": price,
                "area": area,
                "total_units": doc.get("total_units") or metadata.get("total_units"),
            }
            rows.append(row)

        self._df = pd.DataFrame(rows)
        return self._df

    def _extract_price(self, doc: dict) -> Optional[float]:
        """Extract price from document."""
        metadata = doc.get("metadata", {})

        # Try various price field names
        price_fields = ["price", "average_price", "supply_price", "sale_price"]
        for field in price_fields:
            price = doc.get(field) or metadata.get(field)
            if price is not None:
                try:
                    return float(price)
                except (ValueError, TypeError):
                    continue

        return None

    def _extract_area(self, doc: dict) -> Optional[float]:
        """Extract area from document."""
        metadata = doc.get("metadata", {})

        # Try various area field names
        area_fields = ["area", "exclusive_area", "supply_area", "size"]
        for field in area_fields:
            area = doc.get(field) or metadata.get(field)
            if area is not None:
                try:
                    return float(area)
                except (ValueError, TypeError):
                    continue

        # Try to extract from housing_types
        housing_types = doc.get("housing_types") or metadata.get("housing_types", [])
        if housing_types:
            # Extract number from type like "84A" -> 84
            for ht in housing_types:
                if isinstance(ht, str):
                    import re
                    match = re.search(r"(\d+)", ht)
                    if match:
                        return float(match.group(1))

        return None

    def trend(
        self,
        year_range: Optional[tuple[int, int]] = None,
    ) -> pd.DataFrame:
        """
        Analyze price trends over years.

        Args:
            year_range: Optional tuple of (start_year, end_year)

        Returns:
            DataFrame with yearly price trends
        """
        df = self._get_dataframe()

        if df.empty or "price" not in df.columns:
            return pd.DataFrame(columns=[
                "year", "avg_price", "min_price", "max_price",
                "median_price", "count"
            ])

        # Filter by year range
        if year_range:
            df = df[
                (df["year"] >= year_range[0]) &
                (df["year"] <= year_range[1])
            ]

        # Filter rows with valid price
        df_valid = df[df["price"].notna()]

        if df_valid.empty:
            return pd.DataFrame(columns=[
                "year", "avg_price", "min_price", "max_price",
                "median_price", "count"
            ])

        # Group by year and calculate statistics
        yearly_stats = df_valid.groupby("year").agg(
            avg_price=("price", "mean"),
            min_price=("price", "min"),
            max_price=("price", "max"),
            median_price=("price", "median"),
            count=("price", "count"),
        ).reset_index()

        # Round values
        for col in ["avg_price", "min_price", "max_price", "median_price"]:
            yearly_stats[col] = yearly_stats[col].round(2)

        return yearly_stats.sort_values("year")

    def compare_regions(
        self,
        regions: Optional[list[str]] = None,
    ) -> pd.DataFrame:
        """
        Compare prices across regions.

        Args:
            regions: Optional list of regions to compare

        Returns:
            DataFrame with regional price comparison
        """
        df = self._get_dataframe()

        if df.empty:
            return pd.DataFrame(columns=[
                "region", "avg_price", "avg_price_per_sqm",
                "min_price", "max_price", "count"
            ])

        # Filter by specified regions
        if regions:
            df = df[df["region"].isin(regions)]

        # Filter rows with valid price
        df_valid = df[df["price"].notna()]

        if df_valid.empty:
            return pd.DataFrame(columns=[
                "region", "avg_price", "avg_price_per_sqm",
                "min_price", "max_price", "count"
            ])

        # Calculate price per sqm where possible
        df_valid = df_valid.copy()
        df_valid["price_per_sqm"] = df_valid.apply(
            lambda row: row["price"] / row["area"]
            if pd.notna(row["area"]) and row["area"] > 0
            else None,
            axis=1
        )

        # Group by region
        regional_stats = df_valid.groupby("region").agg(
            avg_price=("price", "mean"),
            avg_price_per_sqm=("price_per_sqm", "mean"),
            min_price=("price", "min"),
            max_price=("price", "max"),
            count=("price", "count"),
        ).reset_index()

        # Round values
        for col in ["avg_price", "avg_price_per_sqm", "min_price", "max_price"]:
            regional_stats[col] = regional_stats[col].round(2)

        return regional_stats.sort_values("avg_price", ascending=False)

    def price_per_sqm(
        self,
        documents: Optional[list[dict]] = None,
    ) -> pd.DataFrame:
        """
        Calculate price per square meter for each document.

        Args:
            documents: Optional override documents to analyze

        Returns:
            DataFrame with price per sqm calculations
        """
        if documents:
            self.set_documents(documents)

        df = self._get_dataframe()

        if df.empty:
            return pd.DataFrame(columns=[
                "complex_name", "region", "area", "price", "price_per_sqm"
            ])

        # Filter rows with valid price and area
        df_valid = df[
            (df["price"].notna()) &
            (df["area"].notna()) &
            (df["area"] > 0)
        ].copy()

        if df_valid.empty:
            return pd.DataFrame(columns=[
                "complex_name", "region", "area", "price", "price_per_sqm"
            ])

        # Calculate price per sqm
        df_valid["price_per_sqm"] = (df_valid["price"] / df_valid["area"]).round(2)

        result = df_valid[[
            "complex_name", "region", "area", "price", "price_per_sqm"
        ]].copy()

        return result.sort_values("price_per_sqm", ascending=False)

    def get_price_distribution(self) -> dict[str, Any]:
        """
        Get price distribution statistics.

        Returns:
            Dictionary with distribution statistics
        """
        df = self._get_dataframe()

        if df.empty or "price" not in df.columns:
            return {
                "mean": None,
                "median": None,
                "std": None,
                "min": None,
                "max": None,
                "quartiles": None,
            }

        prices = df["price"].dropna()

        if prices.empty:
            return {
                "mean": None,
                "median": None,
                "std": None,
                "min": None,
                "max": None,
                "quartiles": None,
            }

        quartiles = np.percentile(prices, [25, 50, 75])

        return {
            "mean": round(float(prices.mean()), 2),
            "median": round(float(prices.median()), 2),
            "std": round(float(prices.std()), 2),
            "min": round(float(prices.min()), 2),
            "max": round(float(prices.max()), 2),
            "quartiles": {
                "q1": round(float(quartiles[0]), 2),
                "q2": round(float(quartiles[1]), 2),
                "q3": round(float(quartiles[2]), 2),
            },
        }

    def get_price_changes(self) -> pd.DataFrame:
        """
        Calculate year-over-year price changes.

        Returns:
            DataFrame with price changes
        """
        trend_df = self.trend()

        if len(trend_df) < 2:
            return pd.DataFrame(columns=[
                "year", "avg_price", "change", "change_pct"
            ])

        trend_df = trend_df.copy()
        trend_df["change"] = trend_df["avg_price"].diff()
        trend_df["change_pct"] = (
            trend_df["avg_price"].pct_change() * 100
        ).round(2)

        return trend_df[["year", "avg_price", "change", "change_pct"]]

    def get_regional_ranking(self, metric: str = "avg_price") -> list[dict]:
        """
        Get regional ranking by specified metric.

        Args:
            metric: Metric to rank by (avg_price, avg_price_per_sqm, count)

        Returns:
            List of dictionaries with ranking data
        """
        regional = self.compare_regions()

        if regional.empty:
            return []

        if metric not in regional.columns:
            metric = "avg_price"

        sorted_df = regional.sort_values(metric, ascending=False)

        result = []
        for rank, (_, row) in enumerate(sorted_df.iterrows(), 1):
            result.append({
                "rank": rank,
                "region": row["region"],
                metric: row[metric],
                "count": row["count"],
            })

        return result


if __name__ == "__main__":
    # Test with sample data
    sample_docs = [
        {
            "year": 2023,
            "region": "서울특별시",
            "complex_name": "래미안 원베일리",
            "price": 150000,  # 15억 (만원 단위)
            "area": 84,
        },
        {
            "year": 2023,
            "region": "서울특별시",
            "complex_name": "아크로 리버뷰",
            "price": 180000,
            "area": 114,
        },
        {
            "year": 2024,
            "region": "경기도",
            "complex_name": "판교 더샵",
            "price": 120000,
            "area": 84,
        },
        {
            "year": 2024,
            "region": "서울특별시",
            "complex_name": "반포 자이",
            "price": 200000,
            "area": 84,
        },
        {
            "year": 2025,
            "region": "경기도",
            "complex_name": "위례 푸르지오",
            "price": 90000,
            "area": 59,
        },
    ]

    analyzer = PriceAnalyzer(sample_docs)

    print("=== Price Trend ===")
    print(analyzer.trend())

    print("\n=== Regional Comparison ===")
    print(analyzer.compare_regions())

    print("\n=== Price per SQM ===")
    print(analyzer.price_per_sqm())

    print("\n=== Price Distribution ===")
    dist = analyzer.get_price_distribution()
    for key, value in dist.items():
        print(f"{key}: {value}")

    print("\n=== Price Changes ===")
    print(analyzer.get_price_changes())

    print("\n=== Regional Ranking ===")
    ranking = analyzer.get_regional_ranking()
    for item in ranking:
        print(item)
