from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "src"
FORBIDDEN = ("/portfolio", "/orders")


def test_no_forbidden_endpoints_in_src() -> None:
    files = list(SRC.rglob("*.py"))
    assert files, "no source files found"
    offenders = [
        str(p.relative_to(SRC))
        for p in files
        if any(f in p.read_text(encoding="utf-8").lower() for f in FORBIDDEN)
    ]
    assert not offenders, f"authenticated endpoints referenced in: {offenders}"
