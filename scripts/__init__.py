"""Support the original python -m scripts.NAME commands for both CNNs."""
from package_analysis import scripts as _packaging
from pill_recognition import scripts as _pills

__path__ = [*__path__, *_pills.__path__, *_packaging.__path__]
