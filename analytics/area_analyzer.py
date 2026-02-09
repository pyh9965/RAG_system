"""
Area Analyzer module for apartment area/size analysis.

Provides:
- Area distribution analysis
- Popular size identification
- Regional area comparison
- Housing type analysis
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd


@dataclass
class AreaBin:
    """Container for area range bin."""

    label: str
    min_area: float
    max_area: float
    count: int
    percentage: float


# Standard Korean apartment size categories
AREA_CATEGORIES = [
    {"label": "초소형 (40㎡ 미만)", "min": 0, "max": 40},
    {"label": "소형 (40-60㎡)", "min": 40, "max": 60},
    {"label": "중소형 (60-85㎡)", "min": 60, "max": 85},
    {"label": "중형 (85-102㎡)", "min": 85, "max": 102},
    {"label": "중대형 (102-135㎡)", "min": 102, "max": 135},
    {"label": "대형 (135㎡ 이상)", "min": 135, "max": float("inf")},
]


class AreaAnalyzer:
    """
    Analyzer for apartment area/size data.

    Provides methods for:
    - Area distribution analysis
    - Popular size identification
    - Regional area comparisons
    - Housing type analysis
    """

    def __init__(self, documents: Optional[list[dict]] = None):
        """
        Initialize AreaAnalyzer.

        Args:
            documents: Optional list of document dictionaries with area data
        """
        self._documents = documents or []
        self._df: Optional[pd.DataFrame] = None

    def set_documents(self, documents: list[dict]) -> None:
        """Set documents for analysis."""
        self._documents = documents
        self._df = None  # Reset cached DataFrame

    def _get_dataframe(self) -> pd.DataFrame:
        """Convert documents to DataFrame with area columns."""
        if self._df is not None:
            return self._df

        if not self._documents:
            return pd.DataFrame()

        rows = []
        for doc in self._documents:
            metadata = doc.get("metadata", {})

            # Extract area information
            areas = self._extract_areas(doc)
            housing_types = doc.get("housing_types") or metadata.get("housing_types", [])

            base_row = {
                "year": doc.get("year") or metadata.get("year"),
                "region": doc.get("region") or metadata.get("region"),
                "district": doc.get("district") or metadata.get("district"),
                "complex_name": doc.get("complex_name") or metadata.get("complex_name"),
                "total_units": doc.get("total_units") or metadata.get("total_units"),
            }

            # Create a row for each area/housing type combination
            if areas:
                for area in areas:
                    row = base_row.copy()
                    row["area"] = area
                    row["housing_type"] = self._get_housing_type_for_area(area, housing_types)
                    row["category"] = self._categorize_area(area)
                    rows.append(row)
            elif housing_types:
                for ht in housing_types:
                    row = base_row.copy()
                    area = self._extract_area_from_type(ht)
                    row["area"] = area
                    row["housing_type"] = ht
                    row["category"] = self._categorize_area(area) if area else None
                    rows.append(row)
            else:
                rows.append(base_row)

        self._df = pd.DataFrame(rows)
        return self._df

    def _extract_areas(self, doc: dict) -> list[float]:
        """Extract all areas from document."""
        metadata = doc.get("metadata", {})
        areas = []

        # Check for direct area fields
        area_fields = ["area", "exclusive_area", "supply_area", "areas"]
        for field in area_fields:
            value = doc.get(field) or metadata.get(field)
            if value is not None:
                if isinstance(value, list):
                    for v in value:
                        try:
                            areas.append(float(v))
                        except (ValueError, TypeError):
                            continue
                else:
                    try:
                        areas.append(float(value))
                    except (ValueError, TypeError):
                        continue

        # Extract from housing types if no direct areas
        if not areas:
            housing_types = doc.get("housing_types") or metadata.get("housing_types", [])
            for ht in housing_types:
                area = self._extract_area_from_type(ht)
                if area:
                    areas.append(area)

        return list(set(areas))  # Remove duplicates

    def _extract_area_from_type(self, housing_type: str) -> Optional[float]:
        """Extract area number from housing type string."""
        if not isinstance(housing_type, str):
            return None

        import re
        match = re.search(r"(\d+)", housing_type)
        if match:
            return float(match.group(1))
        return None

    def _get_housing_type_for_area(
        self,
        area: float,
        housing_types: list[str],
    ) -> Optional[str]:
        """Find matching housing type for given area."""
        for ht in housing_types:
            extracted = self._extract_area_from_type(ht)
            if extracted and abs(extracted - area) < 1:
                return ht
        return None

    def _categorize_area(self, area: Optional[float]) -> Optional[str]:
        """Categorize area into standard categories."""
        if area is None:
            return None

        for cat in AREA_CATEGORIES:
            if cat["min"] <= area < cat["max"]:
                return cat["label"]

        return None

    def distribution(
        self,
        documents: Optional[list[dict]] = None,
    ) -> pd.DataFrame:
        """
        Analyze area distribution.

        Args:
            documents: Optional override documents to analyze

        Returns:
            DataFrame with area distribution by category
        """
        if documents:
            self.set_documents(documents)

        df = self._get_dataframe()

        if df.empty or "category" not in df.columns:
            return pd.DataFrame(columns=["category", "count", "percentage"])

        # Count by category
        category_counts = df["category"].value_counts()
        total = len(df[df["category"].notna()])

        rows = []
        for cat in AREA_CATEGORIES:
            label = cat["label"]
            count = category_counts.get(label, 0)
            pct = (count / total * 100) if total > 0 else 0
            rows.append({
                "category": label,
                "count": count,
                "percentage": round(pct, 2),
                "min_area": cat["min"],
                "max_area": cat["max"] if cat["max"] != float("inf") else None,
            })

        return pd.DataFrame(rows)

    def popular_sizes(self, top_n: int = 10) -> pd.DataFrame:
        """
        Identify most popular apartment sizes.

        Args:
            top_n: Number of top sizes to return

        Returns:
            DataFrame with most popular sizes
        """
        df = self._get_dataframe()

        if df.empty or "area" not in df.columns:
            return pd.DataFrame(columns=["area", "housing_type", "count", "percentage"])

        # Filter valid areas
        df_valid = df[df["area"].notna()].copy()

        if df_valid.empty:
            return pd.DataFrame(columns=["area", "housing_type", "count", "percentage"])

        # Round areas to group similar sizes
        df_valid["area_rounded"] = df_valid["area"].round(0)

        # Count by rounded area
        area_counts = df_valid.groupby("area_rounded").agg(
            count=("area", "count"),
            housing_types=("housing_type", lambda x: list(set(x.dropna()))),
        ).reset_index()

        total = len(df_valid)
        area_counts["percentage"] = (area_counts["count"] / total * 100).round(2)

        # Sort by count and take top N
        result = area_counts.nlargest(top_n, "count")

        # Format housing types
        result = result.rename(columns={"area_rounded": "area"})
        result["housing_types"] = result["housing_types"].apply(
            lambda x: ", ".join(x) if x else ""
        )

        return result[["area", "housing_types", "count", "percentage"]]

    def size_by_region(self) -> pd.DataFrame:
        """
        Analyze area distribution by region.

        Returns:
            DataFrame with regional area statistics
        """
        df = self._get_dataframe()

        if df.empty or "area" not in df.columns:
            return pd.DataFrame(columns=[
                "region", "avg_area", "min_area", "max_area",
                "median_area", "count"
            ])

        # Filter valid areas and regions
        df_valid = df[
            (df["area"].notna()) &
            (df["region"].notna())
        ]

        if df_valid.empty:
            return pd.DataFrame(columns=[
                "region", "avg_area", "min_area", "max_area",
                "median_area", "count"
            ])

        # Group by region
        regional_stats = df_valid.groupby("region").agg(
            avg_area=("area", "mean"),
            min_area=("area", "min"),
            max_area=("area", "max"),
            median_area=("area", "median"),
            count=("area", "count"),
        ).reset_index()

        # Round values
        for col in ["avg_area", "min_area", "max_area", "median_area"]:
            regional_stats[col] = regional_stats[col].round(2)

        return regional_stats.sort_values("count", ascending=False)

    def housing_type_analysis(self) -> pd.DataFrame:
        """
        Analyze distribution of housing types.

        Returns:
            DataFrame with housing type statistics
        """
        df = self._get_dataframe()

        if df.empty or "housing_type" not in df.columns:
            return pd.DataFrame(columns=[
                "housing_type", "area", "count", "percentage"
            ])

        # Filter valid housing types
        df_valid = df[df["housing_type"].notna()]

        if df_valid.empty:
            return pd.DataFrame(columns=[
                "housing_type", "area", "count", "percentage"
            ])

        # Count by housing type
        type_stats = df_valid.groupby("housing_type").agg(
            area=("area", "first"),
            count=("housing_type", "count"),
        ).reset_index()

        total = len(df_valid)
        type_stats["percentage"] = (type_stats["count"] / total * 100).round(2)

        return type_stats.sort_values("count", ascending=False)

    def get_area_statistics(self) -> dict[str, Any]:
        """
        Get overall area statistics.

        Returns:
            Dictionary with area statistics
        """
        df = self._get_dataframe()

        if df.empty or "area" not in df.columns:
            return {
                "mean": None,
                "median": None,
                "std": None,
                "min": None,
                "max": None,
                "most_common_category": None,
            }

        areas = df["area"].dropna()

        if areas.empty:
            return {
                "mean": None,
                "median": None,
                "std": None,
                "min": None,
                "max": None,
                "most_common_category": None,
            }

        # Get most common category
        categories = df["category"].dropna()
        most_common = categories.mode()[0] if not categories.empty else None

        return {
            "mean": round(float(areas.mean()), 2),
            "median": round(float(areas.median()), 2),
            "std": round(float(areas.std()), 2),
            "min": round(float(areas.min()), 2),
            "max": round(float(areas.max()), 2),
            "most_common_category": most_common,
        }

    def get_area_histogram_data(
        self,
        bins: int = 20,
    ) -> dict[str, Any]:
        """
        Get data for area histogram.

        Args:
            bins: Number of histogram bins

        Returns:
            Dictionary with histogram data
        """
        df = self._get_dataframe()

        if df.empty or "area" not in df.columns:
            return {"bins": [], "counts": [], "bin_edges": []}

        areas = df["area"].dropna().values

        if len(areas) == 0:
            return {"bins": [], "counts": [], "bin_edges": []}

        counts, bin_edges = np.histogram(areas, bins=bins)

        # Create bin labels
        bin_labels = []
        for i in range(len(bin_edges) - 1):
            label = f"{bin_edges[i]:.0f}-{bin_edges[i+1]:.0f}㎡"
            bin_labels.append(label)

        return {
            "bins": bin_labels,
            "counts": counts.tolist(),
            "bin_edges": bin_edges.tolist(),
        }


if __name__ == "__main__":
    # Test with sample data
    sample_docs = [
        {
            "year": 2024,
            "region": "서울특별시",
            "complex_name": "래미안 원베일리",
            "housing_types": ["59A", "84A", "114A"],
        },
        {
            "year": 2024,
            "region": "서울특별시",
            "complex_name": "아크로 리버뷰",
            "housing_types": ["84A", "84B", "102A"],
        },
        {
            "year": 2024,
            "region": "경기도",
            "complex_name": "판교 더샵",
            "housing_types": ["59A", "59B", "74A"],
        },
        {
            "year": 2025,
            "region": "경기도",
            "complex_name": "위례 푸르지오",
            "housing_types": ["39A", "49A", "59A"],
        },
        {
            "year": 2025,
            "region": "인천광역시",
            "complex_name": "송도 자이",
            "housing_types": ["84A", "102A", "135A"],
        },
    ]

    analyzer = AreaAnalyzer(sample_docs)

    print("=== Area Distribution ===")
    print(analyzer.distribution())

    print("\n=== Popular Sizes ===")
    print(analyzer.popular_sizes())

    print("\n=== Size by Region ===")
    print(analyzer.size_by_region())

    print("\n=== Housing Type Analysis ===")
    print(analyzer.housing_type_analysis())

    print("\n=== Area Statistics ===")
    stats = analyzer.get_area_statistics()
    for key, value in stats.items():
        print(f"{key}: {value}")

    print("\n=== Histogram Data ===")
    hist = analyzer.get_area_histogram_data(bins=10)
    print(f"Bins: {hist['bins']}")
    print(f"Counts: {hist['counts']}")
