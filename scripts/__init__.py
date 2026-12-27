"""Keep existing scripts imports and python -m commands working."""
from pill_recognition import scripts as _impl

__path__ = [*__path__, *_impl.__path__]
