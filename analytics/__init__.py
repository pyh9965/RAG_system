"""
Analytics module for data analysis and visualization.

Provides:
- Basic statistics calculations
- Price analysis
- Area/size analysis
"""

from analytics.statistics import (
    DocumentStats,
    calculate_stats,
    aggregate_by_year,
    aggregate_by_region,
    count_by_category,
    get_summary_metrics,
)
from analytics.price_analyzer import PriceAnalyzer, PriceTrend, RegionalPrice
from analytics.area_analyzer import AreaAnalyzer, AreaBin, AREA_CATEGORIES

__all__ = [
    # Statistics
    "DocumentStats",
    "calculate_stats",
    "aggregate_by_year",
    "aggregate_by_region",
    "count_by_category",
    "get_summary_metrics",
    # Price Analyzer
    "PriceAnalyzer",
    "PriceTrend",
    "RegionalPrice",
    # Area Analyzer
    "AreaAnalyzer",
    "AreaBin",
    "AREA_CATEGORIES",
]
