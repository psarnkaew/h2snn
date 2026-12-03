"""Locate the cloned baseline repositories without installing them.

The baseline authors' code lives in clones under ``vendor/`` at the repository root
(``vendor/HGB/``, ``vendor/SeHGNN/``, ``vendor/PSHGCN/``, ...), next to the legacy CSNN
baseline in ``vendor/csnn/``. None of them is pip-installable in place, and
several use flat intra-package imports (``from model import ...``, ``from utils import
...``) that only resolve when their own directory is on ``sys.path``.

Adapters call :func:`vendor_path` to get a directory and :func:`pushd_sys_path` to add it
for the duration of an import. Paths are added at the *front* so a vendor's ``utils.py``
cannot be shadowed by this project's ``src/utils`` package, and removed afterwards so two
vendors with same-named modules cannot leak into each other.
"""

from __future__ import annotations

import contextlib
import functools
import sys
from pathlib import Path
from typing import Iterator

PROJECT_ROOT = Path(__file__).resolve().parents[3]

#: Every vendored baseline lives under this one directory.
VENDOR_DIR = PROJECT_ROOT / "vendor"

# Directory that must be on sys.path for each vendor's own imports to resolve.
VENDOR_ROOTS: dict[str, Path] = {
    "hgb_nc": VENDOR_DIR / "HGB" / "NC" / "benchmark",
    "hgb_nc_gnn": VENDOR_DIR / "HGB" / "NC" / "benchmark" / "methods" / "GNN",
    "hgb_nc_han": VENDOR_DIR / "HGB" / "NC" / "benchmark" / "methods" / "HAN",
    "hgb_lp": VENDOR_DIR / "HGB" / "LP" / "benchmark",
    "hgb_lp_gnn": VENDOR_DIR / "HGB" / "LP" / "benchmark" / "methods" / "GNN",
    # card 8 C2/C3: HGB's R-GCN and MAGNN code (models only; their runners are not imported)
    "hgb_rgcn_nc": VENDOR_DIR / "HGB" / "NC" / "benchmark" / "methods" / "RGCN",
    "hgb_rgcn_lp": VENDOR_DIR / "HGB" / "LP" / "benchmark" / "methods" / "RGCN",
    "hgb_magnn_nc": VENDOR_DIR / "HGB" / "NC" / "benchmark" / "methods" / "MAGNN",
    "hgb_magnn_lp": VENDOR_DIR / "HGB" / "LP" / "benchmark" / "methods" / "MAGNN",
    "sehgnn": VENDOR_DIR / "SeHGNN" / "hgb",
    # SeHGNN/hgb/utils.py does a bare `from data_loader import data_loader`, which
    # lives one level up in SeHGNN/data/.
    "sehgnn_data": VENDOR_DIR / "SeHGNN" / "data",
    # Card baselines-h2gb C4: SeHGNN's and ChebNetII's own large-graph code (their ogbn / ogb folders).
    "sehgnn_ogbn": VENDOR_DIR / "SeHGNN" / "ogbn",
    "chebnetii_ogb": VENDOR_DIR / "ChebNetII" / "ogb",
    "pshgcn": VENDOR_DIR / "PSHGCN" / "hgb",
    "pshgcn_lp": VENDOR_DIR / "PSHGCN" / "hgb-lp",
    # card 1c F2: PSHGCN's ogbn-mag code (model only; its processing imports sparse_tools)
    "pshgcn_mag": VENDOR_DIR / "PSHGCN" / "ogbn-mag",
    # card 1d H1 (D1-b): sparse_tools as a vendor clone, its CPU extensions built in place
    "sparse_tools": VENDOR_DIR / "sparse_tools",
    "h2sgnn": VENDOR_DIR / "H2SGNN",
    "hetero2net": VENDOR_DIR / "Hetero2Net",
    "chebnetii": VENDOR_DIR / "ChebNetII" / "main",
    "nsd": VENDOR_DIR / "neural-sheaf-diffusion",
    "h2gb": VENDOR_DIR / "H2GB",
    # The authors' own HINormer, not H2GB's (whose transformer stack is commented out).
    "hinormer": VENDOR_DIR / "HINormer",
    # CSNN is the legacy homogeneous baseline that used to live at the repository root.
    "csnn": VENDOR_DIR / "csnn",
    # Card 3 Part A: HetSheaf (package `hetsheaf`, imported through empty package modules; adapters/hetsheaf.py).
    "hetsheaf": VENDOR_DIR / "Heterogeneous-Sheaf-Neural-Networks",
}

#: Vendors that ship a properly namespaced package rather than flat top-level modules.
#: These cannot collide with another vendor, so they are exempt from the eviction below --
#: and must be, because re-importing them re-runs their registration decorators. H2GB
#: raises ``KeyError: Module with 'GraphormerBias' already defined`` on a second import,
#: which would break any loop that fits the same model twice in one process.
NAMESPACED_VENDORS = frozenset({"h2gb", "hetsheaf"})


def vendor_path(name: str) -> Path:
    """Return the on-disk root for one vendored baseline, or raise if it is missing."""

    try:
        path = VENDOR_ROOTS[name]
    except KeyError as exc:
        known = ", ".join(sorted(VENDOR_ROOTS))
        raise KeyError(f"Unknown vendor {name!r}. Known vendors: {known}.") from exc
    if not path.is_dir():
        raise FileNotFoundError(
            f"Baseline repository {name!r} is not present at {path}. Clone it into the "
            "vendor/ directory before running this adapter."
        )
    return path


def available_vendors() -> dict[str, bool]:
    """Map each vendor name to whether its clone is present. Used by the env-check cell."""

    return {name: path.is_dir() for name, path in VENDOR_ROOTS.items()}


def _module_root(module: object) -> Path | None:
    """The vendor root a loaded module came from, if any."""

    filename = getattr(module, "__file__", None)
    if not filename:
        return None
    return _file_root(str(filename))


@functools.lru_cache(maxsize=None)
def _file_root(filename: str) -> Path | None:
    """`_module_root` of a module file, cached per file name (baseline-fixes 2026-12-03).

    `pushd_sys_path` asks this for every loaded module (thousands) on entry and exit, and an adapter may enter it
    once per batch (NSD's rebind). `Path.resolve()` stats each path component; on TSUBAME's Lustre that cost about
    20 s per entry and exit pair, against 0.01-0.06 s of NSD forward and backward. A loaded module's file and the
    vendor roots do not change within a process, so the cached answer is the same answer."""
    try:
        resolved = Path(filename).resolve()
    except (OSError, ValueError):
        return None
    for root in VENDOR_ROOTS.values():
        # Defensive: a root equal to PROJECT_ROOT would contain every vendor and claim
        # modules that belong to a more specific root. (`csnn` used to map there.)
        if root == PROJECT_ROOT:
            continue
        try:
            resolved.relative_to(root)
        except ValueError:
            continue
        return root
    return None


@functools.lru_cache(maxsize=None)
def _top_level_names(root: Path) -> frozenset[str]:
    """Top-level modules and packages of a vendor root (cached per root; the clones do not change in a process)."""
    if not root.is_dir():
        return frozenset()
    return frozenset(entry.stem if entry.suffix == ".py" else entry.name for entry in root.iterdir()
                     if entry.suffix == ".py" or (entry / "__init__.py").exists())


@contextlib.contextmanager
def pushd_sys_path(*names: str) -> Iterator[None]:
    """Temporarily make one or more vendor roots importable.

    Manipulating ``sys.path`` is not enough on its own. These repositories use flat
    top-level module names and several of them collide: PSHGCN and H2SGNN both ship
    ``processing.py``, ``model.py`` and ``dataset_loader.py``, and HGB and SeHGNN both
    ship ``utils``. Because ``sys.modules`` is keyed by bare module name, whichever vendor
    imported first would silently satisfy the second vendor's imports -- H2SGNN would get
    PSHGCN's ``load_dataset`` and fail on an arity mismatch, or worse, succeed with the
    wrong graph.

    So on entry any already-loaded module belonging to a *different* vendor is evicted,
    and on exit modules loaded from the pushed roots are evicted and the originals put
    back. Imports inside the block are therefore always resolved against the requested
    vendor.

    **Construct vendor classes inside the block, not just import them.** PyG's
    ``MessagePassing.__init__`` inspects its subclass's ``message`` signature and resolves
    the annotations through ``sys.modules[cls.__module__]``. If the class is imported here
    but instantiated after the block exits, that lookup raises ``KeyError`` on the evicted
    module name -- which is how ChebNetII's ``ChebnetII_prop`` first failed. NSD and CSNN
    subclass ``MessagePassing`` too.
    """

    roots = [vendor_path(name) for name in names]
    added = [str(root) for root in roots]
    protected = {vendor_path(name) for name in NAMESPACED_VENDORS if name in VENDOR_ROOTS}

    # Evict modules owned by other vendors so their names are free to be re-resolved.
    # Namespaced vendors are left alone: they cannot collide, and re-importing them would
    # re-run their registration side effects.
    displaced: dict[str, object] = {}
    for module_name, module in list(sys.modules.items()):
        owner = _module_root(module)
        if owner is not None and owner not in roots and owner not in protected:
            displaced[module_name] = module
            del sys.modules[module_name]

    # A loaded top-level module outside every vendor (e.g. this project's own `scripts`
    # package) can shadow a vendor module of the same name: HGB's HAN does
    # `from scripts.data_loader import data_loader` (Part P P3). Displace any such module (and
    # its submodules) whose name is a top-level module or package of a pushed root.
    vendor_tops = set().union(*(_top_level_names(root) for root in roots))
    for module_name, module in list(sys.modules.items()):
        top = module_name.split(".", 1)[0]
        if top in vendor_tops and _module_root(module) not in roots and module_name not in displaced:
            displaced[module_name] = module
            del sys.modules[module_name]

    before = set(sys.modules)
    for entry in reversed(added):
        sys.path.insert(0, entry)
    try:
        yield
    finally:
        for entry in added:
            with contextlib.suppress(ValueError):
                sys.path.remove(entry)
        # Drop whatever this block imported from the pushed roots, then restore the
        # modules we displaced, leaving sys.modules as we found it.
        for module_name in set(sys.modules) - before:
            owner = _module_root(sys.modules.get(module_name))
            if owner in roots and owner not in protected:
                del sys.modules[module_name]
        sys.modules.update(displaced)
