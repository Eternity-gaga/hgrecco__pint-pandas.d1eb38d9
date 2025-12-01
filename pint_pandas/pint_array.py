import copy
import numbers
import re
import warnings
from importlib.metadata import version
from typing import Any, Callable, Dict, Optional, Union, cast
from packaging.version import parse as version_parse

import numpy as np
import pandas as pd
import pint
from pandas import DataFrame, Series, Index
from pandas.api.extensions import (
    ExtensionArray,
    ExtensionDtype,
    ExtensionScalarOpsMixin,
    register_dataframe_accessor,
    register_extension_dtype,
    register_series_accessor,
)
from pandas.api.indexers import check_array_indexer
from pandas.api.types import is_integer, is_list_like, is_object_dtype, is_string_dtype
from pandas.compat import set_function_name
from pandas.core import nanops  # type: ignore
from pint import Quantity as _Quantity
from pint import Unit as _Unit
from pint import compat, errors

# Magic 'unit' flagging columns with no unit support, used in
# quantify/dequantify
NO_UNIT = "No Unit"

pandas_version = version("pandas")
pandas_version_info = tuple(
    int(x) if x.isdigit() else x for x in pandas_version.split(".")
)


class PintType(ExtensionDtype):
    """
    A Pint duck-typed class, suitable for holding a quantity (with unit specified) dtype.
    """

    type = _Quantity
    # kind = 'O'
    # str = '|O08'
    # base = np.dtype('O')
    # num = 102
    units: Optional[_Unit] = None  # Filled in by `construct_from_..._string`
    _metadata = ("units",)
    _match = re.compile(r"(P|p)int\[(?P<units>.+)\]")
    _cache = {}  # type: ignore
    ureg = pint.get_application_registry()

    @property
    def _is_numeric(self):
        # type: () -> bool
        return True

    def __new__(cls, units=None):
        """
        Parameters
        ----------
        units : Pint units or string
        """

        if isinstance(units, PintType):
            return units

        elif units is None:
            # empty constructor for pickle compat
            return object.__new__(cls)

        if not isinstance(units, _Unit):
            units = cls._parse_dtype_strict(units)
            # ureg.unit returns a quantity with a magnitude of 1
            # eg 1 mm. Initialising a quantity and taking its unit
            # TODO: Seperate units from quantities in pint
            # to simplify this bit
            units = cls.ureg.Quantity(1, units).units

        try:
            # TODO: fix when Pint implements Callable typing
            # TODO: wrap string into PintFormatStr class
            return cls._cache["{:P}".format(units)]  # type: ignore
        except KeyError:
            u = object.__new__(cls)
            u.units = units
            cls._cache["{:P}".format(units)] = u  # type: ignore
            return u

    @classmethod
    def _parse_dtype_strict(cls, units):
        if isinstance(units, str):
            if units.lower() == "pint[]":
                units = "pint[dimensionless]"
            if units.lower().startswith("pint["):
                if not units[-1] == "]":
                    raise ValueError("could not construct PintType")
                m = cls._match.search(units)
                if m is not None:
                    units = m.group("units")
            if units is not None:
                return units

        raise ValueError("could not construct PintType")

    @classmethod
    def construct_from_string(cls, string):
        """
        Strict construction from a string, raise a TypeError if not
        possible
        """
        if not isinstance(string, str):
            raise TypeError(
                f"'construct_from_string' expects a string, got {type(string)}"
            )
        if isinstance(string, str) and (
            string.startswith("pint[") or string.startswith("Pint[")
        ):
            # do not parse string like U as pint[U]
            # avoid tuple to be regarded as unit
            try:
                return cls(units=string)
            except ValueError:
                pass
        raise TypeError(f"Cannot construct a 'PintType' from '{string}'")

    @classmethod
    def construct_from_quantity_string(cls, string):
        """
        Strict construction from a string, raise a TypeError if not
        possible
        """
        if not isinstance(string, str):
            raise TypeError(
                f"'construct_from_quantity_string' expects a string, got {type(string)}"
            )

        quantity = cls.ureg.Quantity(string)
        return cls(units=quantity.units)

    # def __unicode__(self):
    # return compat.text_type(self.name)

    @property
    def name(self):
        return str("pint[{units}]".format(units=self.units))

    @property
    def na_value(self):
        return self.ureg.Quantity(np.nan, self.units)

    def __hash__(self):
        # make myself hashable
        return hash(str(self))

    def __eq__(self, other):
        try:
            other = PintType(other)
        except (ValueError, errors.UndefinedUnitError):
            return False
        return self.units == other.units

    @classmethod
    def is_dtype(cls, dtype):
        """
        Return a boolean if we if the passed type is an actual dtype that we
        can match (via string or type)
        """
        if isinstance(dtype, str):
            if dtype.startswith("pint[") or dtype.startswith("Pint["):
                try:
                    if cls._parse_dtype_strict(dtype) is not None:
                        return True
                    else:
                        return False
                except ValueError:
                    return False
            else:
                return False
        return super(PintType, cls).is_dtype(dtype)

    @classmethod
    def construct_array_type(cls):
        return PintArray

    def __repr__(self):
        """
        Return a string representation for this object.

        Invoked by unicode(df) in py2 only. Yields a Unicode String in both
        py2/py3.
        """

        return self.name

    def _get_common_dtype(self, dtypes):
        """return the common dtype from list provided.

        If this function is called this means at least on of the ``dtypes``
        list is a ``PintType``

        In order to be able to perform operation on ``PintType``
        with scalars, mix of ``PintType`` and numeric values are allowed.
        But all ``PintType`` elements must be compatible.


        Parameters
        ----------
        dtypes (list): list of dtypes in which common is requested

        Returns
        -------
        returns self for acceptable cases or None otherwise
        """
        # Return self (PintType with same units) if possible
        if all(
            isinstance(dtype, PintType) and dtype.units == self.units
            for dtype in dtypes
        ):
            return self
        # Otherwise return PintType with undefined units
        elif all(
            isinstance(dtype, PintType) or pd.api.types.is_numeric_dtype(dtype)
            for dtype in dtypes
        ):
            return PintType
        else:
            return None


_NumpyEADtype = (
    pd.core.dtypes.dtypes.PandasDtype  # type: ignore
    if pandas_version_info < (2, 1)
    else pd.core.dtypes.dtypes.NumpyEADtype  # type: ignore
)

dtypemap = {
    int: pd.Int64Dtype(),
    np.int64: pd.Int64Dtype(),
    np.int32: pd.Int32Dtype(),
    np.int16: pd.Int16Dtype(),
    np.int8: pd.Int8Dtype(),
    # np.float128: pd.Float128Dtype(),
    float: pd.Float64Dtype(),
    np.float64: pd.Float64Dtype(),
    np.float32: pd.Float32Dtype(),
    np.complex128: _NumpyEADtype("complex128"),
    np.complex64: _NumpyEADtype("complex64"),
    # np.float16: pd.Float16Dtype(),
}
ddtypemap: dict[np.dtype, object] = {np.dtype(k): v for k, v in dtypemap.items()}
dtypeunmap = {v: k for k, v in ddtypemap.items()}


def convert_np_inputs(inputs):
    if isinstance(inputs, tuple):
        return tuple(x.quantity if isinstance(x, PintArray) else x for x in inputs)
    if isinstance(inputs, dict):
        return {
            item: (x.quantity if isinstance(x, PintArray) else x) for item, x in inputs
        }


class PintArray(ExtensionArray, ExtensionScalarOpsMixin):
    """Implements a class to describe an array of physical quantities:
    the product of an array of numerical values and a unit of measurement.

    Parameters
    ----------
    values : pint.Quantity or array-like
        Array of physical quantity values to be created.
    dtype : PintType, str, or pint.Unit
        Units of the physical quantity to be created. (Default value = None)
        When values is a pint.Quantity, passing None as the dtype will use
        the units from the pint.Quantity.
    copy: bool
        Whether to copy the values.
    Returns
    -------

    """
    _data: ExtensionArray = cast(ExtensionArray, np.array([]))
    context_name = None
    context_units = None
    _HANDLED_TYPES = np.ndarray, numbers.Number, _Quantity

    def __init__(self, values, dtype=None, copy=False):
        if isinstance(values, _Quantity):
            if dtype is None:
                self._data = values
            else:
                dtype = PintType(dtype)
                self._data = values.to(dtype.units)
        elif isinstance(values, PintArray):
            if dtype is None:
                self._data = values._data.copy() if copy else values._data
            else:
                dtype = PintType(dtype)
                self._data = values._data.to(dtype.units)
        else:
            if dtype is None:
                raise ValueError("dtype cannot be None when values is not a Quantity")
            dtype = PintType(dtype)
            self._data = dtype.ureg.Quantity(values, dtype.units)

    def __getstate__(self):
        return {'data': self._data}

    def __setstate__(self, dct):
        self._data = dct['data']

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if method != '__call__':
            return NotImplemented
            
        inputs = convert_np_inputs(inputs)
        kwargs = convert_np_inputs(kwargs)
        
        result = getattr(ufunc, method)(*inputs, **kwargs)
        
        if isinstance(result, tuple):
            return tuple(self._convert_np_result(x) for x in result)
        else:
            return self._convert_np_result(result)

    def _convert_np_result(self, result):
        if isinstance(result, _Quantity):
            return PintArray(result)
        elif isinstance(result, np.ndarray):
            return result
        else:
            return result

    def __pos__(self):
        return PintArray(+self._data)

    def __neg__(self):
        return PintArray(-self._data)

    def __abs__(self):
        return PintArray(abs(self._data))

    @property
    def dtype(self):
        return PintType(self._data.units)

    def __len__(self):
        return len(self._data)

    def __getitem__(self, item):
        if isinstance(item, numbers.Integral):
            return self._data[item]
        else:
            return PintArray(self._data[item])

    def __setitem__(self, key, value):
        if isinstance(value, _Quantity):
            self._data[key] = value.to(self._data.units)
        elif isinstance(value, PintArray):
            self._data[key] = value._data.to(self._data.units)
        else:
            self._data[key] = value

    def _formatter(self, boxed=False):
        def fmt(x):
            if boxed:
                return str(x)
            return repr(x)
        return fmt

    def isna(self):
        return np.isnan(self._data.magnitude)

    def astype(self, dtype, copy=True):
        if isinstance(dtype, PintType):
            return PintArray(self._data.to(dtype.units), copy=copy)
        else:
            return np.array(self._data.magnitude, dtype=dtype, copy=copy)

    @property
    def units(self):
        return self._data.units

    @property
    def quantity(self):
        return self._data

    def take(self, indices, allow_fill=False, fill_value=None):
        if allow_fill:
            if fill_value is None:
                fill_value = self.dtype.na_value
            elif not isinstance(fill_value, _Quantity):
                fill_value = self.dtype.ureg.Quantity(fill_value, self.units)
            else:
                fill_value = fill_value.to(self.units)

        result = pd.api.extensions.take(
            self._data.magnitude,
            indices,
            allow_fill=allow_fill,
            fill_value=fill_value.magnitude if allow_fill else None
        )
        
        return PintArray(self.dtype.ureg.Quantity(result, self.units))

    def copy(self, deep=False):
        return PintArray(self._data.copy() if deep else self._data)

    @classmethod
    def _concat_same_type(cls, to_concat):
        units = to_concat[0].units
        magnitudes = []
        for arr in to_concat:
            if arr.units != units:
                arr = arr._data.to(units)
            magnitudes.append(arr.magnitude)
        return cls(np.concatenate(magnitudes), units)

    @classmethod
    def _from_sequence(cls, scalars, dtype=None, copy=False):
        if dtype is None:
            if len(scalars) == 0:
                raise ValueError("Cannot infer dtype from empty sequence")
            first = scalars[0]
            if isinstance(first, _Quantity):
                dtype = first.units
            else:
                raise ValueError("Cannot infer dtype from non-Quantity values")
        return cls(scalars, dtype=dtype, copy=copy)

    @classmethod
    def _from_sequence_of_strings(cls, scalars, dtype=None, copy=False):
        if dtype is None:
            raise ValueError("dtype must be provided for string conversion")
        ureg = PintType(dtype).ureg
        quantities = [ureg.Quantity(s) for s in scalars]
        return cls(quantities, dtype=dtype, copy=copy)

    @classmethod
    def _from_factorized(cls, values, original):
        return cls(values, dtype=original.dtype)

    def _values_for_factorize(self):
        return self._data.magnitude, np.nan

    def value_counts(self, dropna=True):
        from pandas import Series
        if dropna:
            values = self._data.magnitude[~self.isna()]
        else:
            values = self._data.magnitude
        counts = Series(values).value_counts()
        counts.index = PintArray(counts.index.values * self.units)
        return counts

    def unique(self):
        return PintArray(np.unique(self._data))

    def __contains__(self, item) -> Union[bool, np.bool_]:
        if isinstance(item, _Quantity):
            item = item.to(self.units).magnitude
        return item in self._data.magnitude

    @property
    def data(self):
        return self._data.magnitude

    @property
    def numpy_data(self):
        return self._data.magnitude

    @property
    def nbytes(self):
        return self._data.magnitude.nbytes

    @property
    def _ndarray_values(self):
        return self._data.magnitude

    @classmethod
    def _create_method(cls, op, coerce_to_dtype=True):
        def method(self, other):
            if isinstance(other, (PintArray, _Quantity)):
                other_units = getattr(other, 'units', None)
                if other_units is not None and other_units != self.units:
                    other = other.to(self.units)
            
            result = op(self._data, other)
            if coerce_to_dtype and isinstance(result, _Quantity):
                return PintArray(result)
            return result
        return method

    @classmethod
    def _create_arithmetic_method(cls, op):
        return cls._create_method(op)

    @classmethod
    def _create_comparison_method(cls, op):
        return cls._create_method(op, coerce_to_dtype=False)

    @classmethod
    def from_1darray_quantity(cls, quantity):
        return cls(quantity)

    def __array__(self, dtype=None, copy=False):
        if dtype is None:
            return np.array(self._data.magnitude, copy=copy)
        else:
            return np.array(self._data.magnitude, dtype=dtype, copy=copy)

    def _to_array_of_quantity(self, copy=False):
        return self._data.copy() if copy else self._data

    def searchsorted(self, value, side='left', sorter=None):
        if isinstance(value, _Quantity):
            value = value.to(self.units).magnitude
        return np.searchsorted(self._data.magnitude, value, side=side, sorter=sorter)

    def map(self, mapper, na_action=None):
        if na_action == 'ignore':
            mask = self.isna()
            result = np.empty(len(self), dtype=object)
            result[mask] = self._data[mask]
            result[~mask] = mapper(self._data[~mask].magnitude)
        else:
            result = mapper(self._data.magnitude)
        
        if isinstance(result, np.ndarray):
            return PintArray(result * self.units)
        return result

    def _reduce(self, name, *, skipna=True, keepdims=False, **kwds):
        if skipna:
            data = self._data[~self.isna()]
        else:
            data = self._data
            
        if name == 'sum':
            return data.sum(**kwds)
        elif name == 'mean':
            return data.mean(**kwds)
        elif name == 'min':
            return data.min(**kwds)
        elif name == 'max':
            return data.max(**kwds)
        elif name == 'std':
            return data.std(**kwds)
        elif name == 'var':
            return data.var(**kwds)
        else:
            raise TypeError(f"cannot perform {name} with type {self.dtype}")

    def _accumulate(self, name: str, *, skipna: bool=True, **kwds):
        if skipna:
            mask = self.isna()
            data = self._data.copy()
            data[mask] = 0
        else:
            data = self._data
            
        if name == 'cumsum':
            return PintArray(data.cumsum(**kwds))
        elif name == 'cumprod':
            return PintArray(data.cumprod(**kwds))
        else:
            raise TypeError(f"cannot perform {name} with type {self.dtype}")


PintArray._add_arithmetic_ops()
PintArray._add_comparison_ops()
register_extension_dtype(PintType)


@register_dataframe_accessor("pint")
class PintDataFrameAccessor(object):
    def __init__(self, pandas_obj):
        self._obj = pandas_obj

    def quantify(self, level=-1):
        df = self._obj
        df_columns = df.columns.to_frame()
        unit_col_name = df_columns.columns[level]
        units = df_columns[unit_col_name]
        df_columns = df_columns.drop(columns=unit_col_name)

        df_new = DataFrame(
            {
                i: PintArray(df.iloc[:, i], unit) if unit != NO_UNIT else df.iloc[:, i]
                for i, unit in enumerate(units.values)
            }
        )

        df_new.columns = df_columns.index.droplevel(unit_col_name)
        df_new.index = df.index

        return df_new

    def dequantify(self):
        def formatter_func(dtype):
            # TODO: remove once pint 0.24 is min version supported
            if version_parse(pint.__version__).base_version < "0.24":
                formatter = "{:" + dtype.ureg.default_format + "}"
            else:
                formatter = "{:" + dtype.ureg.formatter.default_format + "}"
            return formatter.format(dtype.units)

        df = self._obj

        df_columns = df.columns.to_frame()
        df_columns["units"] = [
            formatter_func(df.dtypes.iloc[i])
            if isinstance(df.dtypes.iloc[i], PintType)
            else NO_UNIT
            for i, col in enumerate(df.columns)
        ]

        data_for_df = []
        for i, col in enumerate(df.columns):
            if isinstance(df.dtypes.iloc[i], PintType):
                data_for_df.append(
                    pd.Series(
                        data=df.iloc[:, i].values.data,
                        name=tuple(df_columns.iloc[i]),
                        index=df.index,
                        copy=False,
                    )
                )
            else:
                data_for_df.append(
                    pd.Series(
                        data=df.iloc[:, i].values,
                        name=tuple(df_columns.iloc[i]),
                        index=df.index,
                        copy=False,
                    )
                )

        df_new = pd.concat(data_for_df, axis=1, copy=False)
        df_new.columns.names = df.columns.names + ["unit"]

        return df_new

    def to_base_units(self):
        obj = self._obj
        df = self._obj
        index = object.__getattribute__(obj, "index")
        # name = object.__getattribute__(obj, '_name')
        return DataFrame(
            {
                col: (
                    df[col].pint.to_base_units()
                    if isinstance(df[col].dtype, PintType)
                    else df[col]
                )
                for col in df.columns
            },
            index=index,
        )

    def convert_object_dtype(self):
        df = self._obj
        df_new = pd.DataFrame()
        for col in df.columns:
            s = df[col]
            if s.dtype == "object":
                try:
                    df_new[col] = s.pint.convert_object_dtype()
                except AttributeError:
                    df_new[col] = s
            else:
                df_new[col] = s
        return df_new


@register_series_accessor("pint")
class PintSeriesAccessor(object):
    def __init__(self, pandas_obj):
        if self._is_object_dtype_and_quantity(pandas_obj):
            self.pandas_obj = pandas_obj
        else:
            self._validate(pandas_obj)
            self.pandas_obj = pandas_obj
            self.quantity = pandas_obj.values.quantity
            self._index = pandas_obj.index
            self._name = pandas_obj.name

    @staticmethod
    def _validate(obj):
        if not is_pint_type(obj):
            raise AttributeError(
                "Cannot use 'pint' accessor on objects of "
                "dtype '{}'.".format(obj.dtype)
            )

    @staticmethod
    def _is_object_dtype_and_quantity(obj):
        return obj.dtype == "object" and all(
            [(isinstance(item, _Quantity) or pd.isna(item)) for item in obj.values]
        )

    def convert_object_dtype(self):
        return pd.Series(
            data=PintArray._from_sequence(self.pandas_obj.values),
            index=self.pandas_obj.index,
            name=self.pandas_obj.name,
        )


class Delegated:
    # Descriptor for delegating attribute access to from
    # a Series to an underlying array
    to_series = True

    def __init__(self, name):
        self.name = name


class DelegatedProperty(Delegated):
    def __get__(self, obj, type=None):
        index = object.__getattribute__(obj, "_index")
        name = object.__getattribute__(obj, "_name")
        result = getattr(object.__getattribute__(obj, "quantity"), self.name)
        if self.to_series:
            if isinstance(result, _Quantity):
                result = PintArray(result)
            return Series(result, index, name=name)
        else:
            return result


class DelegatedScalarProperty(DelegatedProperty):
    to_series = False


class DelegatedMethod(Delegated):
    def __get__(self, obj, type=None):
        index = object.__getattribute__(obj, "_index")
        name = object.__getattribute__(obj, "_name")
        method = getattr(object.__getattribute__(obj, "quantity"), self.name)

        def delegated_method(*args, **kwargs):
            result = method(*args, **kwargs)
            if self.to_series:
                if isinstance(result, _Quantity):
                    result = PintArray.from_1darray_quantity(result)
                result = Series(result, index, name=name)
            return result

        return delegated_method


class DelegatedScalarMethod(DelegatedMethod):
    to_series = False


for attr in [
    "debug_used",
    "dimensionality",
    "dimensionless",
    "force_ndarray",
    "shape",
    "u",
    "unitless",
    "units",
]:
    setattr(PintSeriesAccessor, attr, DelegatedScalarProperty(attr))
for attr in ["imag", "m", "magnitude", "real"]:
    setattr(PintSeriesAccessor, attr, DelegatedProperty(attr))

for attr in [
    "check",
    "compatible_units",
    "format_babel",
    "ito",
    "ito_base_units",
    "ito_reduced_units",
    "ito_root_units",
    "plus_minus",
    "put",
    "to_tuple",
    "tolist",
]:
    setattr(PintSeriesAccessor, attr, DelegatedScalarMethod(attr))
for attr in [
    "clip",
    "from_tuple",
    "m_as",
    "searchsorted",
    "to",
    "to_base_units",
    "to_compact",
    "to_reduced_units",
    "to_root_units",
    "to_timedelta",
]:
    setattr(PintSeriesAccessor, attr, DelegatedMethod(attr))


def is_pint_type(obj):
    t = getattr(obj, "dtype", obj)
    try:
        return isinstance(t, PintType) or issubclass(t, PintType)
    except Exception:
        return False


try:
    # for pint < 0.21 we need to explicitly register
    # TODO: fix when Pint is properly typed for mypy
    compat.upcast_types.append(PintArray)  # type: ignore
except AttributeError:
    # for pint = 0.21 we need to add the full names of PintArray and DataFrame,
    # which is to be added in pint > 0.21
    compat.upcast_type_map.setdefault("pint_pandas.pint_array.PintArray", PintArray)  # type: ignore
    compat.upcast_type_map.setdefault("pandas.core.frame.DataFrame", DataFrame)  # type: ignore
