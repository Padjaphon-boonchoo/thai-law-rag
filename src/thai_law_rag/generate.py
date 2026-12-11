"""Write an answer from the retrieved sections with Gemini.

Optional: without GEMINI_API_KEY the app still works and shows the matching sections.
"""

import os
from collections.abc import Iterator

from thai_law_rag.config import DEFAULT_GEMINI_MODEL, LAWS_BY_SLUG
from thai_law_rag.retrieve import Hit, section_label

SYSTEM_PROMPT = """\
คุณเป็นผู้ช่วยอธิบายกฎหมายไทยให้คนทั่วไปเข้าใจ ตอบเป็นภาษาไทยที่อ่านง่าย

กติกา:
- ตอบจาก "ตัวบทที่ค้นพบ" ที่ให้มาเท่านั้น ห้ามใช้ความรู้อื่นนอกเหนือจากนั้น
- อ้างมาตราในวงเล็บเหลี่ยมทุกครั้งที่ใช้ข้อมูล เช่น [PDPA มาตรา 24] ใช้ชื่อที่อยู่ในหัวข้อของตัวบท
- ถ้าตัวบทที่ให้มาไม่พอจะตอบ ให้บอกตรง ๆ ว่าไม่พบในตัวบทที่ค้นได้ อย่าเดา
- ถ้ามีทั้งฉบับเดิมและฉบับแก้ไขเพิ่มเติม ให้ถือตามฉบับแก้ไขที่ใหม่กว่า และบอกผู้อ่านว่ามีการแก้ไข
- ถ้ามีโทษ ให้บอกอัตราโทษตามตัวบท
- เริ่มด้วยคำตอบสั้น ๆ 1-2 ประโยค แล้วค่อยอธิบายรายละเอียด
- ไม่ต้องใส่คำเตือนว่าไม่ใช่คำปรึกษากฎหมาย แอปแสดงคำเตือนนั้นไว้แล้ว
"""


def api_key() -> str | None:
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")


def build_prompt(question: str, hits: list[Hit]) -> str:
    blocks = []
    for h in hits:
        law = LAWS_BY_SLUG[h.section.law]
        note = f" (แก้ไขเพิ่มเติม {LAWS_BY_SLUG[law.amends].short})" if law.amends else ""
        blocks.append(f"### {section_label(h.section)}{note}\n{h.section.text}")
    context = "\n\n".join(blocks)
    return f"ตัวบทที่ค้นพบ:\n\n{context}\n\n---\nคำถาม: {question}"


def stream_answer(question: str, hits: list[Hit], key: str, model: str | None = None) -> Iterator[str]:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=key)
    stream = client.models.generate_content_stream(
        model=model or os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
        contents=build_prompt(question, hits),
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=0.2),
    )
    for chunk in stream:
        if chunk.text:
            yield chunk.text
