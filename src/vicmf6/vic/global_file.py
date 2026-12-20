"""Write the VIC global file used by the CESM driver.

The study's global file stays unchanged. Directives that the driver sets are
removed before their replacements are appended, so no setting appears twice."""

from __future__ import annotations

from datetime import datetime


def render_directives(lines, settings, *, omit=()):
    """Preserve template lines except directives replaced or removed by the driver."""
    owned = settings.keys() | set(omit)
    result = []
    for line in lines:
        words = line.split(maxsplit=1)
        if not words or words[0].upper() not in owned:
            result.append(line)
    result.extend(
        f"{key:<11} {value}" for key, value in settings.items() if value is not None
    )
    return "\n".join(result) + "\n"


def _seconds_since_midnight(timestamp: datetime) -> int:
    return timestamp.hour * 3600 + timestamp.minute * 60 + timestamp.second
