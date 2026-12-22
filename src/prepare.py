"""Добавление недостающих правил в .gitignore или раздела в README. Запуск из корня."""
import argparse
from pathlib import Path


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--readme",action="store_true",help="Дополнить только README.md")
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    file=root/("README.md" if args.readme else ".gitignore")
    old=file.read_text(encoding="utf-8-sig") if file.exists() else ""
    if args.readme:
        add=(root/"docs"/"README_steps.md").read_text(encoding="utf8")
        if add.strip().splitlines()[0] in old:
            print("Раздел уже добавлен")
            return
    else:
        rules=[".venv/","__pycache__/","*.py[cod]",".ipynb_checkpoints/",".ruff_cache/",
               "data/raw/","data/interim/","data/processed/","reports/","*.sqlite","*.sqlite-*",
               "*.db","*.parquet","*.feather","*.pkl",".env",".env.*","!.env.example"]
        if "# LR1 local files" in old:
            print("Правила уже добавлены. Проверь git check-ignore .env")
            return
        add="# LR1 local files\n"+"\n".join(rules)
    with file.open("a",encoding="utf-8") as f:
        f.write(("\n\n" if old else "")+add.strip()+"\n")
    print("Дополнен файл",file.name)


if __name__=="__main__":
    main()
