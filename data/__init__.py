"""Compatibility for imports such as data.pill_dataset."""
from pill_recognition import data as _pill_data

__path__ = [*__path__, *_pill_data.__path__]
