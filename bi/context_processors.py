from pathlib import Path

CSS = Path(__file__).resolve().parent / "static" / "bi" / "style.css"


def asset_version(request):
    """Version string for static files: changes whenever style.css changes, so browsers never keep a stale copy."""
    try:
        return {"asset_version": int(CSS.stat().st_mtime)}
    except OSError:
        return {"asset_version": 0}
