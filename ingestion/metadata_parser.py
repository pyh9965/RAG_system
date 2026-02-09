"""
Metadata Parser module for Korean apartment announcement documents.

Extracts structured metadata using regex patterns:
- Year
- Region/District
- Complex name
- Application schedule
- Move-in date
"""

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


@dataclass
class DateRange:
    """Represents a date range."""

    start: Optional[datetime] = None
    end: Optional[datetime] = None
    raw_text: str = ""

    def __str__(self) -> str:
        if self.start and self.end:
            return f"{self.start.strftime('%Y-%m-%d')} ~ {self.end.strftime('%Y-%m-%d')}"
        elif self.start:
            return self.start.strftime("%Y-%m-%d")
        return self.raw_text


@dataclass
class ApplicationSchedule:
    """Represents apartment application schedule."""

    special_supply: Optional[DateRange] = None  # 특별공급
    first_priority: Optional[DateRange] = None  # 1순위
    second_priority: Optional[DateRange] = None  # 2순위
    announcement_date: Optional[datetime] = None  # 당첨자 발표일
    contract_period: Optional[DateRange] = None  # 계약 기간
    raw_text: str = ""


@dataclass
class DocumentMetadata:
    """Comprehensive metadata extracted from apartment announcement."""

    # Basic info
    year: Optional[int] = None
    region: Optional[str] = None  # 시/도
    district: Optional[str] = None  # 구/군
    complex_name: Optional[str] = None  # 단지명
    address: Optional[str] = None  # 상세 주소

    # Supply info
    total_units: Optional[int] = None  # 총 세대수
    building_count: Optional[int] = None  # 동 수
    housing_types: list[str] = field(default_factory=list)  # 주택형

    # Schedule
    schedule: Optional[ApplicationSchedule] = None
    move_in_date: Optional[str] = None  # 입주예정일

    # Document info
    announcement_date: Optional[datetime] = None  # 공고일
    announcement_number: Optional[str] = None  # 공고번호

    # Additional
    constructor: Optional[str] = None  # 시공사
    developer: Optional[str] = None  # 시행사

    confidence: float = 0.0

    def to_dict(self) -> dict:
        """Convert metadata to dictionary."""
        return {
            "year": self.year,
            "region": self.region,
            "district": self.district,
            "complex_name": self.complex_name,
            "address": self.address,
            "total_units": self.total_units,
            "building_count": self.building_count,
            "housing_types": self.housing_types,
            "move_in_date": self.move_in_date,
            "announcement_date": (
                self.announcement_date.strftime("%Y-%m-%d")
                if self.announcement_date
                else None
            ),
            "announcement_number": self.announcement_number,
            "constructor": self.constructor,
            "developer": self.developer,
            "confidence": self.confidence,
        }


class MetadataParser:
    """
    Parser for extracting metadata from Korean apartment announcement documents.

    Uses regex patterns to extract:
    - Year and dates
    - Geographic location
    - Complex information
    - Application schedules
    - Move-in dates
    """

    # Region patterns (Korean administrative divisions)
    REGION_PATTERNS = {
        "서울": "서울특별시",
        "부산": "부산광역시",
        "대구": "대구광역시",
        "인천": "인천광역시",
        "광주": "광주광역시",
        "대전": "대전광역시",
        "울산": "울산광역시",
        "세종": "세종특별자치시",
        "경기": "경기도",
        "강원": "강원도",
        "충북": "충청북도",
        "충남": "충청남도",
        "전북": "전라북도",
        "전남": "전라남도",
        "경북": "경상북도",
        "경남": "경상남도",
        "제주": "제주특별자치도",
    }

    # Regex patterns for extraction
    PATTERNS = {
        "year": re.compile(r"(20\d{2})\s*[년.]"),
        "date": re.compile(
            r"(20\d{2})[.\-/년]\s*(\d{1,2})[.\-/월]\s*(\d{1,2})[일]?"
        ),
        "district": re.compile(r"([가-힣]+(?:구|군|시))\s"),
        "dong": re.compile(r"([가-힣]+동)\s"),
        "complex_name": re.compile(
            r"[「『\[]?\s*([가-힣A-Za-z0-9\s]+(?:아파트|APT|주택|타운|빌|힐스|자이|래미안|푸르지오|롯데캐슬|e편한세상|더샵|SK뷰|힐스테이트|파크|시티|센트럴|하이츠|빌라|연희))"
        ),
        "units": re.compile(r"(?:총|전체)?\s*(\d{1,5})\s*세대"),
        "buildings": re.compile(r"(\d{1,3})\s*(?:개)?동"),
        "housing_type": re.compile(r"(\d{2,3}[A-Z]?)\s*(?:타입|형|㎡)"),
        "move_in": re.compile(
            r"입주\s*(?:예정\s*)?[일:]*\s*(20\d{2})[.\-/년]?\s*(\d{1,2})[.\-/월]?\s*(?:(\d{1,2})[일]?)?\s*(?:예정|경)?"
        ),
        "announcement_no": re.compile(r"(?:공고\s*(?:번호|제)?\s*[:]?\s*)([가-힣0-9\-]+호?)"),
        "constructor": re.compile(
            r"(?:시공[사:]?\s*[:]?\s*)([가-힣A-Za-z]+(?:건설|산업|E&C|씨앤씨))"
        ),
        "developer": re.compile(
            r"(?:시행[사:]?\s*[:]?\s*)([가-힣A-Za-z]+(?:개발|부동산|PFV|신탁))"
        ),
        "address": re.compile(
            r"((?:서울|부산|대구|인천|광주|대전|울산|세종|경기|강원|충북|충남|전북|전남|경북|경남|제주)[가-힣\s]+(?:구|군|시)[가-힣\s]+(?:동|읍|면)[가-힣0-9\s\-]+)"
        ),
    }

    # Schedule-related patterns
    SCHEDULE_PATTERNS = {
        "special": re.compile(
            r"특별\s*공급[:\s]*(20\d{2})[.\-/년]?\s*(\d{1,2})[.\-/월]?\s*(\d{1,2})[일]?"
        ),
        "first": re.compile(
            r"1\s*순위[:\s]*(20\d{2})[.\-/년]?\s*(\d{1,2})[.\-/월]?\s*(\d{1,2})[일]?"
        ),
        "second": re.compile(
            r"2\s*순위[:\s]*(20\d{2})[.\-/년]?\s*(\d{1,2})[.\-/월]?\s*(\d{1,2})[일]?"
        ),
        "winner": re.compile(
            r"당첨자?\s*발표[:\s]*(20\d{2})[.\-/년]?\s*(\d{1,2})[.\-/월]?\s*(\d{1,2})[일]?"
        ),
        "contract": re.compile(
            r"계약\s*(?:기간)?[:\s]*(20\d{2})[.\-/년]?\s*(\d{1,2})[.\-/월]?\s*(\d{1,2})[일]?"
        ),
    }

    def __init__(self):
        """Initialize metadata parser."""
        pass

    def parse(self, text: str, filename: Optional[str] = None) -> DocumentMetadata:
        """
        Parse metadata from document text.

        Args:
            text: Document text content
            filename: Optional filename for additional context

        Returns:
            DocumentMetadata with extracted information
        """
        metadata = DocumentMetadata()
        confidence_factors = []

        # Extract year
        year = self._extract_year(text, filename)
        if year:
            metadata.year = year
            confidence_factors.append(1.0)

        # Extract region and district
        region, district = self._extract_location(text)
        if region:
            metadata.region = region
            confidence_factors.append(1.0)
        if district:
            metadata.district = district
            confidence_factors.append(1.0)

        # Extract complex name
        complex_name = self._extract_complex_name(text, filename)
        if complex_name:
            metadata.complex_name = complex_name
            confidence_factors.append(1.0)

        # Extract address
        address = self._extract_address(text)
        if address:
            metadata.address = address
            confidence_factors.append(0.8)

        # Extract unit information
        units = self._extract_units(text)
        if units:
            metadata.total_units = units
            confidence_factors.append(0.8)

        # Extract building count
        buildings = self._extract_buildings(text)
        if buildings:
            metadata.building_count = buildings
            confidence_factors.append(0.7)

        # Extract housing types
        housing_types = self._extract_housing_types(text)
        if housing_types:
            metadata.housing_types = housing_types
            confidence_factors.append(0.8)

        # Extract schedule
        schedule = self._extract_schedule(text)
        if schedule:
            metadata.schedule = schedule
            confidence_factors.append(0.9)

        # Extract move-in date
        move_in = self._extract_move_in_date(text)
        if move_in:
            metadata.move_in_date = move_in
            confidence_factors.append(0.9)

        # Extract announcement info
        announcement_no = self._extract_announcement_number(text)
        if announcement_no:
            metadata.announcement_number = announcement_no
            confidence_factors.append(0.7)

        # Extract constructor/developer
        constructor = self._extract_constructor(text)
        if constructor:
            metadata.constructor = constructor
            confidence_factors.append(0.7)

        developer = self._extract_developer(text)
        if developer:
            metadata.developer = developer
            confidence_factors.append(0.7)

        # Calculate overall confidence
        if confidence_factors:
            metadata.confidence = sum(confidence_factors) / len(confidence_factors)

        return metadata

    def _extract_year(
        self, text: str, filename: Optional[str] = None
    ) -> Optional[int]:
        """Extract year from text or filename."""
        # Try filename first (often contains year)
        if filename:
            # Pattern like "260108" or "2026" in filename
            year_match = re.search(r"(20\d{2})", filename)
            if year_match:
                return int(year_match.group(1))

            # Pattern like "26" meaning 2026
            short_year = re.search(r"^(\d{2})", filename)
            if short_year:
                year = int(short_year.group(1))
                if 20 <= year <= 35:  # Reasonable range for 2020-2035
                    return 2000 + year

        # Try from text
        match = self.PATTERNS["year"].search(text)
        if match:
            return int(match.group(1))

        return None

    def _extract_location(
        self, text: str
    ) -> tuple[Optional[str], Optional[str]]:
        """Extract region and district from text."""
        region = None
        district = None

        # Look for full region names
        for short, full in self.REGION_PATTERNS.items():
            if short in text or full in text:
                region = full
                break

        # Extract district
        district_match = self.PATTERNS["district"].search(text)
        if district_match:
            district = district_match.group(1)

        return region, district

    def _extract_complex_name(
        self, text: str, filename: Optional[str] = None
    ) -> Optional[str]:
        """Extract apartment complex name."""
        # Try from filename
        if filename:
            # Pattern: often "단지명_입주자모집공고" in filename
            name_match = re.search(
                r"[_\-]?([가-힣A-Za-z\s]+(?:연희|푸르지오|힐스|자이|래미안|아파트|파크|시티))",
                filename,
            )
            if name_match:
                name = name_match.group(1).strip()
                if len(name) >= 2:
                    return name

        # Try from text
        match = self.PATTERNS["complex_name"].search(text)
        if match:
            name = match.group(1).strip()
            # Clean up brackets
            name = re.sub(r"[「『\[\]』」]", "", name)
            return name.strip()

        return None

    def _extract_address(self, text: str) -> Optional[str]:
        """Extract full address."""
        match = self.PATTERNS["address"].search(text)
        if match:
            address = match.group(1).strip()
            # Clean up extra spaces
            address = re.sub(r"\s+", " ", address)
            return address
        return None

    def _extract_units(self, text: str) -> Optional[int]:
        """Extract total number of units."""
        match = self.PATTERNS["units"].search(text)
        if match:
            return int(match.group(1))
        return None

    def _extract_buildings(self, text: str) -> Optional[int]:
        """Extract number of buildings."""
        match = self.PATTERNS["buildings"].search(text)
        if match:
            return int(match.group(1))
        return None

    def _extract_housing_types(self, text: str) -> list[str]:
        """Extract housing type codes."""
        matches = self.PATTERNS["housing_type"].findall(text)
        # Remove duplicates while preserving order
        seen = set()
        types = []
        for t in matches:
            if t not in seen:
                seen.add(t)
                types.append(t)
        return types

    def _extract_schedule(self, text: str) -> Optional[ApplicationSchedule]:
        """Extract application schedule dates."""
        schedule = ApplicationSchedule()
        has_data = False

        # Extract special supply date
        match = self.SCHEDULE_PATTERNS["special"].search(text)
        if match:
            schedule.special_supply = self._parse_date_match(match)
            has_data = True

        # Extract first priority date
        match = self.SCHEDULE_PATTERNS["first"].search(text)
        if match:
            schedule.first_priority = self._parse_date_match(match)
            has_data = True

        # Extract second priority date
        match = self.SCHEDULE_PATTERNS["second"].search(text)
        if match:
            schedule.second_priority = self._parse_date_match(match)
            has_data = True

        # Extract winner announcement date
        match = self.SCHEDULE_PATTERNS["winner"].search(text)
        if match:
            try:
                schedule.announcement_date = datetime(
                    int(match.group(1)),
                    int(match.group(2)),
                    int(match.group(3)),
                )
                has_data = True
            except (ValueError, IndexError):
                pass

        # Extract contract period
        match = self.SCHEDULE_PATTERNS["contract"].search(text)
        if match:
            schedule.contract_period = self._parse_date_match(match)
            has_data = True

        return schedule if has_data else None

    def _parse_date_match(self, match: re.Match) -> DateRange:
        """Parse regex match into DateRange."""
        try:
            year = int(match.group(1))
            month = int(match.group(2))
            day = int(match.group(3)) if match.lastindex >= 3 else 1

            return DateRange(
                start=datetime(year, month, day),
                raw_text=match.group(0),
            )
        except (ValueError, IndexError):
            return DateRange(raw_text=match.group(0))

    def _extract_move_in_date(self, text: str) -> Optional[str]:
        """Extract expected move-in date."""
        match = self.PATTERNS["move_in"].search(text)
        if match:
            year = match.group(1)
            month = match.group(2)
            day = match.group(3) if match.lastindex >= 3 and match.group(3) else ""

            if day:
                return f"{year}년 {month}월 {day}일"
            return f"{year}년 {month}월"

        return None

    def _extract_announcement_number(self, text: str) -> Optional[str]:
        """Extract announcement number."""
        match = self.PATTERNS["announcement_no"].search(text)
        if match:
            return match.group(1)
        return None

    def _extract_constructor(self, text: str) -> Optional[str]:
        """Extract constructor company name."""
        match = self.PATTERNS["constructor"].search(text)
        if match:
            return match.group(1)
        return None

    def _extract_developer(self, text: str) -> Optional[str]:
        """Extract developer company name."""
        match = self.PATTERNS["developer"].search(text)
        if match:
            return match.group(1)
        return None

    def parse_from_filename(self, filename: str) -> dict:
        """
        Extract metadata from filename alone.

        Args:
            filename: PDF filename

        Returns:
            Dictionary with extracted info
        """
        result = {}

        # Extract year from filename
        year_match = re.search(r"^(\d{2})", filename)
        if year_match:
            short_year = int(year_match.group(1))
            if 20 <= short_year <= 35:
                result["year"] = 2000 + short_year

        # Extract complex name
        name_match = re.search(r"[_\-]([가-힣A-Za-z\s]+)[_\-]", filename)
        if name_match:
            result["complex_name"] = name_match.group(1).strip()

        return result


if __name__ == "__main__":
    # Test with sample text
    sample_text = """
    입주자모집공고

    제2026-001호

    드파인 연희 아파트 입주자 모집공고

    1. 공급위치: 서울특별시 서대문구 연희동 123-45
    2. 공급규모: 총 500세대 (5개동)
    3. 주택형: 59A, 59B, 84A, 84B 타입

    청약일정
    - 특별공급: 2026.01.15
    - 1순위: 2026.01.16
    - 2순위: 2026.01.17
    - 당첨자 발표: 2026.01.24

    입주예정일: 2028년 3월 예정

    시행사: 드파인개발
    시공사: 현대건설
    """

    parser = MetadataParser()
    filename = "260108_드파인 연희_입주자모집공고(최종).pdf"

    metadata = parser.parse(sample_text, filename)

    print("=== Extracted Metadata ===")
    for key, value in metadata.to_dict().items():
        if value:
            print(f"{key}: {value}")
