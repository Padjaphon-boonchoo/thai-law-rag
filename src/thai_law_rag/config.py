"""Paths and the list of laws in the corpus."""

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
SECTIONS_PATH = DATA_DIR / "sections.jsonl"
EVAL_PATH = DATA_DIR / "eval_questions.jsonl"
INDEX_DIR = DATA_DIR / "index"

# Best model in docs/retrieval_eval.md that fits Streamlit Community Cloud (~1 GB RAM).
# multilingual-e5-large scores higher but needs more memory than the free tier offers.
DEFAULT_EMBEDDING_MODEL = "google/embeddinggemma-300m"
# "Latest Flash" alias, so the default keeps working when Google retires a version.
DEFAULT_GEMINI_MODEL = "gemini-flash-latest"


@dataclass(frozen=True)
class Law:
    slug: str
    title: str  # page title on th.wikisource.org, also the official name
    short: str  # name people actually use
    amends: str | None = None  # slug of the act this one amends


LAWS: list[Law] = [
    Law("pdpa-2562", "พระราชบัญญัติคุ้มครองข้อมูลส่วนบุคคล พ.ศ. 2562", "พ.ร.บ.คุ้มครองข้อมูลส่วนบุคคล (PDPA)"),
    Law(
        "computer-crime-2550",
        "พระราชบัญญัติว่าด้วยการกระทำความผิดเกี่ยวกับคอมพิวเตอร์ พ.ศ. 2550",
        "พ.ร.บ.คอมพิวเตอร์ 2550",
    ),
    Law(
        "computer-crime-2560",
        "พระราชบัญญัติว่าด้วยการกระทำความผิดเกี่ยวกับคอมพิวเตอร์ (ฉบับที่ 2) พ.ศ. 2560",
        "พ.ร.บ.คอมพิวเตอร์ (ฉบับที่ 2) 2560",
        amends="computer-crime-2550",
    ),
    Law("dormitory-2558", "พระราชบัญญัติหอพัก พ.ศ. 2558", "พ.ร.บ.หอพัก"),
    Law(
        "animal-welfare-2557",
        "พระราชบัญญัติป้องกันการทารุณกรรมและการจัดสวัสดิภาพสัตว์ พ.ศ. 2557",
        "พ.ร.บ.ป้องกันการทารุณกรรมสัตว์",
    ),
    Law("alcohol-2551", "พระราชบัญญัติควบคุมเครื่องดื่มแอลกอฮอล์ พ.ศ. 2551", "พ.ร.บ.ควบคุมเครื่องดื่มแอลกอฮอล์ 2551"),
    Law(
        "alcohol-2568",
        "พระราชบัญญัติควบคุมเครื่องดื่มแอลกอฮอล์ (ฉบับที่ 2) พ.ศ. 2568",
        "พ.ร.บ.ควบคุมเครื่องดื่มแอลกอฮอล์ (ฉบับที่ 2) 2568",
        amends="alcohol-2551",
    ),
    Law("gender-equality-2558", "พระราชบัญญัติความเท่าเทียมระหว่างเพศ พ.ศ. 2558", "พ.ร.บ.ความเท่าเทียมระหว่างเพศ"),
]

LAWS_BY_SLUG = {law.slug: law for law in LAWS}
