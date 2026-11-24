"""Rutas del proyecto. Solo rutas, sin crear carpetas ni leer nada."""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent

# Datos descargados (fuera de git)
DATA_DIR = ROOT_DIR / "data"
GOV_UK_DIR = DATA_DIR / "gov_uk"
NEWS_DIR = GOV_UK_DIR / "news"
CONTENT_DIR = GOV_UK_DIR / "content"
CORPUS_PATH = GOV_UK_DIR / "corpus.jsonl"

# Construcción del conjunto de datos, un subdirectorio por paso
DATASET_DIR = ROOT_DIR / "dataset"
CORPUS_STEP_DIR = DATASET_DIR / "00_corpus"
CORPUS_MANUAL_REMOVALS_PATH = CORPUS_STEP_DIR / "manual_removals.json"
CORPUS_REMOVED_PATH = CORPUS_STEP_DIR / "removed.json"
ROLE_HOLDERS_PATH = DATASET_DIR / "01_changes" / "role_holders.json"
ROLE_HOLDERS_REVIEWED_PATH = DATASET_DIR / "01_changes" / "role_holders_reviewed.json"
EVIDENCE_DIR = DATASET_DIR / "02_evidence"
PROMPTS_DIR = ROOT_DIR / "prompts"
PROMPTS_ROLE_HOLDERS_EVIDENCE_PATH = PROMPTS_DIR / "02_role_holders_evidence.txt"
REGISTRY_DIR = DATASET_DIR / "03_registry"
REGISTRY_NAMES_PATH = REGISTRY_DIR / "names.json"
REGISTRY_ROLES_PATH = REGISTRY_DIR / "roles.json"
PLAN_DIR = DATASET_DIR / "04_plan"
QUESTIONS_DIR = ROOT_DIR / "questions"

# Evaluación
PROMPTS_READER_PATH = PROMPTS_DIR / "reader.txt"
PROMPTS_READER_LME_PATH = PROMPTS_DIR / "reader_lme.txt"
RESULTS_DIR = ROOT_DIR / "results"

# LongMemEval-S
LME_DIR = DATA_DIR / "longmemeval"
LME_PATH = LME_DIR / "longmemeval_s_cleaned.json"