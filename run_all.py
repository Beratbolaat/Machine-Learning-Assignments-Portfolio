from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

scripts = [
    ROOT / "src" / "01_regression_error_evaluation.py",
    ROOT / "src" / "02_classification_model_evaluation.py",
    ROOT / "src" / "03_telco_churn_ml_project.py",
]

for script in scripts:
    print("\n" + "=" * 90)
    print(f"Çalıştırılıyor: {script.name}")
    print("=" * 90)
    subprocess.run([sys.executable, str(script)], check=True)
