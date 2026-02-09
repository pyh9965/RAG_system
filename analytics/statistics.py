"""
Statistics module for basic statistical calculations on document data.

Provides functions for:
- Document statistics calculation
- Year-based aggregation
- Region-based aggregation
- Category counting
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Optional

import pandas as pd


@dataclass
class DocumentStats:
    """Container for document statistics."""

    total_count: int = 0
    total_units: int = 0
    average_units: float = 0.0
    regions: dict[str, int] = None
    years: dict[int, int] = None
    housing_types: dict[str, int] = None
    constructors: dict[str, int] = None

    def __post_init__(self):
        if self.regions is None:
            self.regions = {}
        if self.years is None:
            self.years = {}
        if self.housing_types is None:
            self.housing_types = {}
        if self.constructors is None:
            self.constructors = {}

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "total_count": self.total_count,
            "total_units": self.total_units,
            "average_units": round(self.average_units, 2),
            "regions": self.regions,
            "years": self.years,
            "housing_types": self.housing_types,
            "constructors": self.constructors,
        }


def calculate_stats(documents: list[dict]) -> DocumentStats:
    """
    Calculate comprehensive statistics from document list.

    Args:
        documents: List of document dictionaries with metadata

    Returns:
        DocumentStats object with calculated statistics
    """
    if not documents:
        return DocumentStats()

    stats = DocumentStats()
    stats.total_count = len(documents)

    # Calculate total units
    units_list = []
    for doc in documents:
        units = doc.get("total_units") or doc.get("metadata", {}).get("total_units")
        if units and isinstance(units, (int, float)):
            units_list.append(int(units))

    stats.total_units = sum(units_list)
    stats.average_units = stats.total_units / len(units_list) if units_list else 0.0

    # Count by region
    regions = []
    for doc in documents:
        region = doc.get("region") or doc.get("metadata", {}).get("region")
        if region:
            regions.append(region)
    stats.regions = dict(Counter(regions).most_common())

    # Count by year
    years = []
    for doc in documents:
        year = doc.get("year") or doc.get("metadata", {}).get("year")
        if year and isinstance(year, (int, float)):
            years.append(int(year))
    stats.years = dict(sorted(Counter(years).items()))

    # Count housing types
    housing_types = []
    for doc in documents:
        types = doc.get("housing_types") or doc.get("metadata", {}).get("housing_types", [])
        if isinstance(types, list):
            housing_types.extend(types)
        elif isinstance(types, str):
            housing_types.append(types)
    stats.housing_types = dict(Counter(housing_types).most_common(10))

    # Count constructors
    constructors = []
    for doc in documents:
        constructor = doc.get("constructor") or doc.get("metadata", {}).get("constructor")
        if constructor:
            constructors.append(constructor)
    stats.constructors = dict(Counter(constructors).most_common(10))

    return stats


def aggregate_by_year(documents: list[dict]) -> pd.DataFrame:
    """
    Aggregate documents by year.

    Args:
        documents: List of document dictionaries

    Returns:
        DataFrame with year-based aggregation
    """
    if not documents:
        return pd.DataFrame(columns=["year", "count", "total_units", "avg_units"])

    yearly_data = defaultdict(lambda: {"count": 0, "total_units": 0})

    for doc in documents:
        year = doc.get("year") or doc.get("metadata", {}).get("year")
        if not year:
            continue

        year = int(year)
        yearly_data[year]["count"] += 1

        units = doc.get("total_units") or doc.get("metadata", {}).get("total_units")
        if units and isinstance(units, (int, float)):
            yearly_data[year]["total_units"] += int(units)

    # Convert to DataFrame
    rows = []
    for year, data in sorted(yearly_data.items()):
        avg_units = data["total_units"] / data["count"] if data["count"] > 0 else 0
        rows.append({
            "year": year,
            "count": data["count"],
            "total_units": data["total_units"],
            "avg_units": round(avg_units, 2),
        })

    return pd.DataFrame(rows)


def aggregate_by_region(documents: list[dict]) -> pd.DataFrame:
    """
    Aggregate documents by region.

    Args:
        documents: List of document dictionaries

    Returns:
        DataFrame with region-based aggregation
    """
    if not documents:
        return pd.DataFrame(columns=["region", "count", "total_units", "avg_units"])

    region_data = defaultdict(lambda: {"count": 0, "total_units": 0})

    for doc in documents:
        region = doc.get("region") or doc.get("metadata", {}).get("region")
        if not region:
            region = "미분류"

        region_data[region]["count"] += 1

        units = doc.get("total_units") or doc.get("metadata", {}).get("total_units")
        if units and isinstance(units, (int, float)):
            region_data[region]["total_units"] += int(units)

    # Convert to DataFrame
    rows = []
    for region, data in region_data.items():
        avg_units = data["total_units"] / data["count"] if data["count"] > 0 else 0
        rows.append({
            "region": region,
            "count": data["count"],
            "total_units": data["total_units"],
            "avg_units": round(avg_units, 2),
        })

    df = pd.DataFrame(rows)
    return df.sort_values("count", ascending=False).reset_index(drop=True)


def count_by_category(
    documents: list[dict],
    category: str,
    top_n: Optional[int] = None,
) -> dict[str, int]:
    """
    Count documents by a specific category field.

    Args:
        documents: List of document dictionaries
        category: Field name to count by
        top_n: Optional limit to top N items

    Returns:
        Dictionary with category values and counts
    """
    if not documents:
        return {}

    values = []
    for doc in documents:
        value = doc.get(category) or doc.get("metadata", {}).get(category)
        if value:
            if isinstance(value, list):
                values.extend(value)
            else:
                values.append(value)

    counter = Counter(values)

    if top_n:
        return dict(counter.most_common(top_n))

    return dict(counter.most_common())


def get_summary_metrics(documents: list[dict]) -> dict[str, Any]:
    """
    Get summary metrics for dashboard display.

    Args:
        documents: List of document dictionaries

    Returns:
        Dictionary with key metrics
    """
    stats = calculate_stats(documents)
    yearly = aggregate_by_year(documents)
    regional = aggregate_by_region(documents)

    # Calculate year-over-year growth
    yoy_growth = None
    if len(yearly) >= 2:
        current_year = yearly.iloc[-1]
        previous_year = yearly.iloc[-2]
        if previous_year["count"] > 0:
            yoy_growth = ((current_year["count"] - previous_year["count"])
                         / previous_year["count"] * 100)

    # Get top region
    top_region = regional.iloc[0]["region"] if len(regional) > 0 else None
    top_region_count = regional.iloc[0]["count"] if len(regional) > 0 else 0

    return {
        "total_documents": stats.total_count,
        "total_units": stats.total_units,
        "average_units": stats.average_units,
        "unique_regions": len(stats.regions),
        "year_range": {
            "min": min(stats.years.keys()) if stats.years else None,
            "max": max(stats.years.keys()) if stats.years else None,
        },
        "yoy_growth": round(yoy_growth, 2) if yoy_growth else None,
        "top_region": top_region,
        "top_region_count": top_region_count,
        "top_constructor": list(stats.constructors.keys())[0] if stats.constructors else None,
    }


if __name__ == "__main__":
    # Test with sample data
    sample_docs = [
        {
            "year": 2024,
            "region": "서울특별시",
            "total_units": 500,
            "housing_types": ["59A", "84A"],
            "constructor": "현대건설",
        },
        {
            "year": 2024,
            "region": "경기도",
            "total_units": 800,
            "housing_types": ["59A", "59B", "84A"],
            "constructor": "삼성물산",
        },
        {
            "year": 2025,
            "region": "서울특별시",
            "total_units": 600,
            "housing_types": ["84A", "84B"],
            "constructor": "현대건설",
        },
    ]

    print("=== Document Stats ===")
    stats = calculate_stats(sample_docs)
    for key, value in stats.to_dict().items():
        print(f"{key}: {value}")

    print("\n=== Yearly Aggregation ===")
    yearly = aggregate_by_year(sample_docs)
    print(yearly)

    print("\n=== Regional Aggregation ===")
    regional = aggregate_by_region(sample_docs)
    print(regional)

    print("\n=== Category Count (housing_types) ===")
    types_count = count_by_category(sample_docs, "housing_types")
    print(types_count)

    print("\n=== Summary Metrics ===")
    metrics = get_summary_metrics(sample_docs)
    for key, value in metrics.items():
        print(f"{key}: {value}")
