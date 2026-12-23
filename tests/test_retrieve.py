import pytest

from thai_law_rag.corpus import Section
from thai_law_rag.generate import build_prompt
from thai_law_rag.retrieve import Hit, Retriever, split_passages, tokenize
from thai_law_rag.text import to_arabic

SECTIONS = [
    Section("pdpa-2562#24", "pdpa-2562", "24", "หมวด 2", "มาตรา 24 ห้ามมิให้ผู้ควบคุมข้อมูลส่วนบุคคลเก็บรวบรวมข้อมูล"),
    Section("dormitory-2558#10", "dormitory-2558", "10", "", "มาตรา 10 ผู้ประกอบกิจการหอพักอาจเรียกเก็บค่าเช่าล่วงหน้า"),
    Section("animal-welfare-2557#20", "animal-welfare-2557", "20", "", "มาตรา 20 ห้ามมิให้ผู้ใดกระทำการทารุณกรรมสัตว์"),
]


def test_thai_digits_become_arabic():
    assert to_arabic("มาตรา ๒๔ (๑)") == "มาตรา 24 (1)"


def test_tokenize_splits_thai_and_drops_stopwords_but_keeps_negation():
    tokens = tokenize("ผู้ควบคุมข้อมูลเก็บข้อมูลโดยไม่ขอความยินยอมได้ไหม มาตรา ๒๔")
    assert "ผู้ควบคุม" in tokens
    assert "ความยินยอม" in tokens
    assert "ไม่" in tokens
    assert "24" in tokens
    assert " " not in tokens


def test_split_passages_respects_size_and_keeps_all_text():
    text = "\n".join(["ก" * 150, "ข" * 150, "ค" * 150, "ง " * 400])
    passages = split_passages(text, size=400)
    assert all(len(p) <= 400 for p in passages)
    assert "".join(passages).replace("\n", "").replace(" ", "") == text.replace("\n", "").replace(" ", "")


@pytest.fixture(scope="module")
def retriever():
    return Retriever(SECTIONS)


def test_bm25_finds_the_matching_law(retriever):
    hits = retriever.search("หอพักเก็บค่าเช่าล่วงหน้าได้ไหม", k=1, method="bm25")
    assert hits[0].section.id == "dormitory-2558#10"
    assert hits[0].rank == 1


def test_law_filter(retriever):
    hits = retriever.search("ห้ามมิให้", k=3, method="bm25", laws=["animal-welfare-2557"])
    assert [h.section.law for h in hits] == ["animal-welfare-2557"]


def test_unknown_method(retriever):
    with pytest.raises(ValueError):
        retriever.search("คำถาม", method="magic")


def test_prompt_cites_sections_and_marks_amendments():
    amendment = Section("computer-crime-2560#8", "computer-crime-2560", "8", "", "มาตรา 8 ให้ยกเลิกความในมาตรา 14")
    prompt = build_prompt("คำถาม?", [Hit(SECTIONS[0], 1.0, 1), Hit(amendment, 0.5, 2)])
    assert "### พ.ร.บ.คุ้มครองข้อมูลส่วนบุคคล (PDPA) มาตรา 24" in prompt
    assert "แก้ไขเพิ่มเติม พ.ร.บ.คอมพิวเตอร์ 2550" in prompt
    assert prompt.endswith("คำถาม: คำถาม?")


def test_load_retriever_falls_back_when_model_download_fails(monkeypatch):
    import thai_law_rag.retrieve as retrieve

    def offline(*args, **kwargs):
        raise ConnectionError("huggingface.co unreachable")

    monkeypatch.setattr(retrieve, "load_sections", lambda: SECTIONS)
    monkeypatch.setattr(retrieve, "DenseIndex", offline)
    retriever, error = retrieve.load_retriever()
    assert error is not None and "ConnectionError" in error
    hits = retriever.search("หอพักเก็บค่าเช่าล่วงหน้าได้ไหม", k=1, method="bm25")
    assert hits[0].section.id == "dormitory-2558#10"


def test_per_question_csv_has_one_row_per_question(tmp_path):
    import csv

    from thai_law_rag.evaluate import score, write_per_question

    questions = [
        {"question": "หอพักเก็บค่าเช่าล่วงหน้าได้ไหม", "relevant": ["dormitory-2558#10"]},
        {"question": "ทารุณกรรมสัตว์", "relevant": ["animal-welfare-2557#20"]},
    ]
    result = score(Retriever(SECTIONS), "bm25", questions, "BM25")
    path = tmp_path / "ranks.csv"
    write_per_question([result], path)
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert len(rows) == 2
    assert rows[0]["first_correct_rank"] == "1"
    assert rows[0]["relevant"] == "dormitory-2558#10"
