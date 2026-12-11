from thai_law_rag.config import Law
from thai_law_rag.corpus import html_to_lines, parse_sections

ACT = Law("test-act", "พระราชบัญญัติทดสอบ พ.ศ. 2560", "พ.ร.บ.ทดสอบ")
AMENDMENT = Law("test-amend", "พระราชบัญญัติทดสอบ (ฉบับที่ 2) พ.ศ. 2565", "พ.ร.บ.ทดสอบ 2", amends="test-act")

PAGE = """
<div>พระราชบัญญัติทดสอบ พ.ศ. 2560</div>
<div>สารบัญ</div><div>พระราชบัญญัติ</div><div>หมวด</div><div>หมายเหตุ</div>
<p>ตราราชโองการ</p><p>พระราชบัญญัติ</p><p>ทดสอบ</p>
<p>โดยที่เป็นการสมควรมีกฎหมายทดสอบ</p>
<p>มาตรา<span>๑</span>พระราชบัญญัตินี้เรียกว่า “พระราชบัญญัติทดสอบ พ.ศ. ๒๕๖๐”</p>
<p>หมวด ๑</p><p>บททั่วไป</p>
<p>มาตรา ๒ ห้ามมิให้ผู้ใดทำสิ่งต้องห้าม เว้นแต่</p>
<p>(๑)<span>ได้รับอนุญาต</span></p>
<p>ความในวรรคหนึ่งไม่ใช้บังคับแก่เด็ก</p>
<p>บทเฉพาะกาล</p>
<p>มาตรา ๓ ให้ใช้บังคับเมื่อพ้นหนึ่งปี</p>
<p>ผู้รับสนองพระบรมราชโองการ</p><p>นายกรัฐมนตรี</p>
<p>หมายเหตุ :- เหตุผลในการประกาศใช้พระราชบัญญัติฉบับนี้ คือ เพื่อทดสอบ</p>
<h2>บรรณานุกรม[แก้ไข]</h2><p>มาตรา 7 สิ่งต่อไปนี้ไม่ถือว่าเป็นงานอันมีลิขสิทธิ์</p>
"""

AMENDMENT_PAGE = """
<p>พระราชบัญญัติ</p>
<p>มาตรา ๑ พระราชบัญญัตินี้เรียกว่า “พระราชบัญญัติทดสอบ (ฉบับที่ ๒)”</p>
<p>มาตรา ๒ ให้เพิ่มความต่อไปนี้เป็นมาตรา ๒/๑ แห่งพระราชบัญญัติทดสอบ</p>
<p>มาตรา ๒/๑ ผู้ใดฝ่าฝืนต้องระวางโทษปรับ”</p>
<p>มาตรา ๓ ให้ยกเลิกความในมาตรา ๓ และให้ใช้ความต่อไปนี้แทน</p>
<p>มาตรา ๓ ให้ใช้บังคับทันที”</p>
<p>มาตรา ๔ ให้นายกรัฐมนตรีรักษาการ</p>
"""


def test_parses_sections_chapters_and_notes():
    sections = parse_sections(ACT, html_to_lines(PAGE))
    by_number = {s.number: s for s in sections}

    assert [s.number for s in sections] == ["คำปรารภ", "1", "2", "3", "เหตุผล"]
    assert by_number["1"].text.startswith("มาตรา 1 พระราชบัญญัตินี้เรียกว่า")
    assert by_number["2"].chapter == "หมวด 1 บททั่วไป"
    assert by_number["3"].chapter == "บทเฉพาะกาล"
    assert by_number["2"].id == "test-act#2"


def test_keeps_paragraphs_and_items_with_their_section():
    section = {s.number: s for s in parse_sections(ACT, html_to_lines(PAGE))}["2"]
    assert section.text.splitlines() == [
        "มาตรา 2 ห้ามมิให้ผู้ใดทำสิ่งต้องห้าม เว้นแต่",
        "(1) ได้รับอนุญาต",
        "ความในวรรคหนึ่งไม่ใช้บังคับแก่เด็ก",
    ]


def test_drops_signature_and_wikisource_footer():
    sections = parse_sections(ACT, html_to_lines(PAGE))
    text = "\n".join(s.text for s in sections)
    assert "นายกรัฐมนตรี" not in text
    assert "ลิขสิทธิ์" not in text
    assert sections[-1].text == "เหตุผลในการประกาศใช้พระราชบัญญัติฉบับนี้ คือ เพื่อทดสอบ"


def test_amending_act_keeps_quoted_sections_inside_the_amending_section():
    sections = parse_sections(AMENDMENT, html_to_lines(AMENDMENT_PAGE))
    numbered = [s for s in sections if s.number[0].isdigit()]

    assert [s.number for s in numbered] == ["1", "2", "3", "4"]
    assert "มาตรา 2/1 ผู้ใดฝ่าฝืน" in numbered[1].text
    assert "มาตรา 3 ให้ใช้บังคับทันที" in numbered[2].text
