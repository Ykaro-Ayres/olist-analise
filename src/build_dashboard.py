"""Gera docs/index.html (dashboard para o GitHub Pages) a partir do template e de docs/data.json."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def main():
    template = (ROOT / "dashboard" / "template.html").read_text(encoding="utf-8")
    data = (ROOT / "docs" / "data.json").read_text(encoding="utf-8")
    html = template.replace("/*__DATA__*/null", data)
    (ROOT / "docs" / "index.html").write_text(html, encoding="utf-8")
    print("docs/index.html gerado")

if __name__ == "__main__":
    main()
