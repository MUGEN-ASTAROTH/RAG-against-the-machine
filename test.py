from pathlib import Path

folder = Path("./data")

for file in folder.rglob("*"):
    if file.is_file():
        print(file.name)