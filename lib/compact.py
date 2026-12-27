"""Import path used by joblib models saved before the Imago rename."""

from lib.imago import ImagoRegressor as CompactRegressor

__all__ = ["CompactRegressor"]
