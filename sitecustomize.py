"""Compat shim para ejecutar MLflow en Python 3.14.

MLflow (algunas versiones) intenta importar importlib.abc.Traversable,
que fue removido en Python 3.14. Este parche restaura el atributo
usando importlib.resources.abc.Traversable.
"""

from __future__ import annotations

import importlib.abc as _importlib_abc

if not hasattr(_importlib_abc, "Traversable"):
    from importlib.resources.abc import Traversable as _Traversable

    _importlib_abc.Traversable = _Traversable
