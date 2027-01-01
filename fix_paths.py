"""Point the file paths saved in the database at THIS project folder.
Put this file next to run.py, stop the app, then run:  python fix_paths.py
"""
import shutil
import sqlite3
from pathlib import Path

base = Path(__file__).resolve().parent
db = base / "instance" / "fraudshield.db"
if not db.exists():
    raise SystemExit("Database not found. Put fix_paths.py next to run.py.")
shutil.copy(db, db.parent / (db.name + ".backup"))

columns = {
    "datasets": ["file_path", "processed_path"],
    "preprocessing_runs": ["processed_path", "artifact_path"],
    "experiments": ["artifact_path"],
    "batch_jobs": ["stored_filename", "results_path", "errors_path"],
}
con = sqlite3.connect(db)
changed = 0
for table, names in columns.items():
    for col in names:
        for rowid, value in con.execute(f"SELECT rowid, {col} FROM {table}").fetchall():
            if not value:
                continue
            parts = value.replace("\\", "/").split("/")
            for top in ("data", "uploads", "artifacts"):
                if top in parts:
                    start = len(parts) - 1 - parts[::-1].index(top)
                    new = base.joinpath(*parts[start:])
                    if new.exists() and str(new) != value:
                        con.execute(f"UPDATE {table} SET {col}=? WHERE rowid=?", (str(new), rowid))
                        changed += 1
                    break
con.commit()
con.close()
print(f"Updated {changed} paths. Backup saved as instance/fraudshield.db.backup")