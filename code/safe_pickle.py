"""Allow-list unpickler for the HUST pickles (pickles can execute code; only these classes may be built).
The opcodes of all 77 files were also scanned statically before first use: they reference nothing else."""
import pickle, importlib, io

ALLOW = {("pandas.core.indexes.range", "RangeIndex"), ("builtins", "slice"), ("numpy.core.multiarray", "scalar"),
         ("pandas.core.internals.managers", "BlockManager"), ("numpy.core.multiarray", "_reconstruct"), ("numpy", "ndarray"),
         ("pandas.core.frame", "DataFrame"), ("pandas.core.indexes.base", "_new_Index"), ("pandas.core.indexes.base", "Index"),
         ("numpy", "dtype")}


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, mod, name):
        if (mod, name) not in ALLOW:
            raise pickle.UnpicklingError(f"blocked {mod}.{name}")
        if mod.startswith("numpy.core"):
            try:
                return getattr(importlib.import_module(mod.replace("numpy.core", "numpy._core")), name)
            except ImportError:
                pass
        return getattr(importlib.import_module(mod), name)


def safe_load(b):
    return SafeUnpickler(io.BytesIO(b)).load()
