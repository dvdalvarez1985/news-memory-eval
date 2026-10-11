import calendar
from datetime import date


def get_months(start: str, end: str) -> list[dict[str, str]]:
    first, last = date.fromisoformat(start), date.fromisoformat(end)
    year, month = first.year, first.month
    months = []
    while (year, month) <= (last.year, last.month):
        days = calendar.monthrange(year, month)[1]
        months.append({"from": f"{year}-{month:02d}-01", "to": f"{year}-{month:02d}-{days}"})
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return months