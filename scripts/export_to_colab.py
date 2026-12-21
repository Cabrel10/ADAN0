#!/usr/bin/env python3
"""Export datasets pour Colab GPU training.

Zippe les datasets train/val et le parquet de features pour upload vers Colab.
Les zips sont optimisés (compression élevée) pour minimiser le temps d'upload.
"""
import zipfile
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).parent.parent
OUTPUT_DIR = ROOT / 'colab_exports'
OUTPUT_DIR.mkdir(exist_ok=True)

timestamp = datetime.now().strftime('%Y%m%d_%H%M')

print("=" * 80)
print(f"EXPORT DATASETS POUR COLAB - {timestamp}")
print("=" * 80)

# 1. Zipper les datasets
datasets = [
    ('data/plan_dataset/train_v2_stride7', f'train_v2_stride7_{timestamp}.zip'),
    ('data/plan_dataset/val_v2_stride7', f'val_v2_stride7_{timestamp}.zip'),
]

for src_dir, zip_name in datasets:
    src_path = ROOT / src_dir
    zip_path = OUTPUT_DIR / zip_name
    
    if not src_path.exists():
        print(f"❌ {src_dir} introuvable")
        continue
    
    print(f"\nZipping {src_dir} → {zip_name}")
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for file in src_path.rglob('*'):
            if file.is_file():
                arcname = file.relative_to(src_path.parent)
                zf.write(file, arcname)
                if file.suffix == '.parquet':
                    size_mb = file.stat().st_size / (1024**2)
                    print(f"  + {arcname} ({size_mb:.1f} MB)")
    
    zip_size_mb = zip_path.stat().st_size / (1024**2)
    print(f"✅ Créé: {zip_path} ({zip_size_mb:.1f} MB)")

# 2. Zipper le fichier de features brutes (optionnel, déjà dans datasets)
features_file = ROOT / 'data/processed/BTCUSDT_binance/BTCUSDT_5m_featured.parquet'
if features_file.exists():
    zip_path = OUTPUT_DIR / f'BTCUSDT_5m_featured_{timestamp}.zip'
    print(f"\nZipping {features_file.name} → {zip_path.name}")
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        zf.write(features_file, features_file.name)
    
    orig_mb = features_file.stat().st_size / (1024**2)
    zip_mb = zip_path.stat().st_size / (1024**2)
    print(f"✅ Créé: {zip_path} ({zip_mb:.1f} MB, ratio {zip_mb/orig_mb:.1%})")

print("\n" + "=" * 80)
print("RÉSUMÉ")
print("=" * 80)
print(f"Dossier export: {OUTPUT_DIR}")
print("\nFichiers créés:")
for f in sorted(OUTPUT_DIR.glob('*.zip')):
    size_mb = f.stat().st_size / (1024**2)
    print(f"  {f.name:40s} {size_mb:>8.1f} MB")

print("\n" + "=" * 80)
print("PROCHAINE ÉTAPE")
print("=" * 80)
print("1. Uploader ces zips sur Google Drive")
print("2. Dans Colab, monter Drive: from google.colab import drive; drive.mount('/content/drive')")
print("3. Unzipper: !unzip /content/drive/MyDrive/adan0/train_*.zip -d data/plan_dataset/")
print("4. Lancer training avec GPU")
