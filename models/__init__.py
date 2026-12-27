"""Keep existing models imports and python -m commands working."""
from pill_recognition import models as _impl

__path__ = [*__path__, *_impl.__path__]
