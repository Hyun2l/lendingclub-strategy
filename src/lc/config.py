from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data'
RAW_CSV = DATA / 'raw' / 'lending_club_2020_train.csv'
TRAIN_PARQUET = DATA / 'processed' / 'lc_train.parquet'
TREASURY = {36: DATA / 'external' / 'GS3.csv', 60: DATA / 'external' / 'GS5.csv'}
RESULTS = ROOT / 'results'

FEE = 0.01                                             # 투자자 수수료(받은 돈의 1%)
QS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]      # 비교하는 승인비율
SEEDS = [0, 1, 2]
