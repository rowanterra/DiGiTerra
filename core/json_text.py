"""JSON that a browser can read.

Python writes an infinite or a missing number as Infinity or NaN, and JSON has neither, so the
page cannot read the whole answer. A run of RANSAC or OPTICS ended without a result on the page
for that reason, because each has an infinite setting. An infinite number goes out as the text
"inf" or "-inf", and a missing number as null.
"""

import json
import math
from typing import Any

from flask.json.provider import DefaultJSONProvider


def readable(value: Any) -> Any:
    """The value with no infinite and no missing number."""
    if isinstance(value, float) and not math.isfinite(value):
        return None if math.isnan(value) else ("inf" if value > 0 else "-inf")
    if isinstance(value, dict):
        return {readable(k) if isinstance(k, float) else k: readable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [readable(v) for v in value]
    return value


def dumps(value: Any, **options: Any) -> str:
    """json.dumps for the page. The value is walked through only when it has such a number."""
    options["allow_nan"] = False
    try:
        return json.dumps(value, **options)
    except ValueError:
        return json.dumps(readable(value), **options)


class JsonOfThePage(DefaultJSONProvider):
    """The JSON of every route."""

    def dumps(self, obj: Any, **kwargs: Any) -> str:
        kwargs["allow_nan"] = False
        try:
            return super().dumps(obj, **kwargs)
        except ValueError:
            return super().dumps(readable(obj), **kwargs)
