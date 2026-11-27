"""Python child-process startup hook, on sys.path only during deterministic fitting."""
import os

if os.environ.get('EGO_DETERMINISTIC_CONTOUR') == '1':
    try:
        from solver_determinism import configure_torch
        configure_torch()
    except Exception as exc:
        # Python normally only prints sitecustomize failures and continues.
        raise SystemExit(f'Deterministic solver initialization failed: {exc!r}') from exc
