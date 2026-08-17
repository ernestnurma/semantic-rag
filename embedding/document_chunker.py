import truststore
truststore.inject_into_ssl()

import re
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List, Dict, Any

@dataclass
class DocumentChunk:
    chunk_id: str
    text: str              # Embedded text (includes metadata header prepended)
    raw_content: str       # Pure chunk content
    file_path: str
    department: str
    doc_type: str
    doc_title: str
    section_breadcrumb: str
    chunk_index: int
    char_count: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class CorporateDocumentChunker:
    """
    Semantic chunker optimized for Russian corporate & banking Markdown documents.
    Preserves heading hierarchies, section breadcrumbs, and tables.
    """
    def __init__(self, target_chunk_size: int = 1000, overlap: int = 150):
        self.target_chunk_size = target_chunk_size
        self.overlap = overlap

    def extract_metadata(self, rel_path: Path) -> tuple[str, str, str]:
        parts = rel_path.parts
        department = parts[0] if len(parts) > 1 else "Общий"
        doc_type = parts[1] if len(parts) > 2 else "Прочее"
        doc_title = rel_path.stem
        return department, doc_type, doc_title

    def chunk_document(self, content: str, rel_path: Path) -> List[DocumentChunk]:
        department, doc_type, doc_title = self.extract_metadata(rel_path)
        file_path_str = str(rel_path)

        lines = content.splitlines()
        chunks: List[DocumentChunk] = []

        heading_stack: List[tuple[int, str]] = []  # list of (level, heading_text)
        current_section_blocks: List[str] = []
        current_block: List[str] = []
        in_table = False

        def get_breadcrumb() -> str:
            if not heading_stack:
                return doc_title
            return " > ".join([h[1] for h in heading_stack])

        def flush_current_block():
            if current_block:
                block_text = "\n".join(current_block).strip()
                if block_text:
                    current_section_blocks.append(block_text)
                current_block.clear()

        def create_chunks_from_section(section_text: str, breadcrumb: str) -> List[str]:
            if len(section_text) <= self.target_chunk_size:
                return [section_text]
            
            # Sub-split long section by paragraphs
            paragraphs = [p.strip() for p in section_text.split("\n\n") if p.strip()]
            sub_chunks = []
            cur_acc = []
            cur_len = 0

            for p in paragraphs:
                p_len = len(p)
                if cur_len + p_len > self.target_chunk_size and cur_acc:
                    sub_chunks.append("\n\n".join(cur_acc))
                    # Overlap: keep last paragraph if short
                    if len(cur_acc[-1]) < self.overlap:
                        cur_acc = [cur_acc[-1], p]
                        cur_len = len(cur_acc[0]) + p_len
                    else:
                        cur_acc = [p]
                        cur_len = p_len
                else:
                    cur_acc.append(p)
                    cur_len += p_len

            if cur_acc:
                sub_chunks.append("\n\n".join(cur_acc))

            return sub_chunks

        def finalize_section():
            flush_current_block()
            if not current_section_blocks:
                return

            full_section_text = "\n\n".join(current_section_blocks).strip()
            current_section_blocks.clear()

            if not full_section_text:
                return

            breadcrumb = get_breadcrumb()
            sub_texts = create_chunks_from_section(full_section_text, breadcrumb)

            for sub in sub_texts:
                if not sub.strip():
                    continue
                c_idx = len(chunks)
                chunk_id = f"{file_path_str}#{c_idx}"
                
                # Contextual header prepended for embeddings & LLM retrieval context
                header_context = f"[Документ: {doc_title} | Отдел: {department} | Раздел: {breadcrumb}]\n"
                embedded_text = header_context + sub

                chunk = DocumentChunk(
                    chunk_id=chunk_id,
                    text=embedded_text,
                    raw_content=sub,
                    file_path=file_path_str,
                    department=department,
                    doc_type=doc_type,
                    doc_title=doc_title,
                    section_breadcrumb=breadcrumb,
                    chunk_index=c_idx,
                    char_count=len(embedded_text)
                )
                chunks.append(chunk)

        heading_re = re.compile(r"^(#{1,6})\s+(.+)$")
        numbered_sec_re = re.compile(r"^([I|V|X\d]+[\.\)]\s+.+)$")

        for line in lines:
            line_str = line.rstrip()
            stripped = line_str.strip()

            # Check if line is a markdown header
            m = heading_re.match(stripped)
            if m:
                finalize_section()
                level = len(m.group(1))
                h_text = re.sub(r"[*_`]", "", m.group(2)).strip()
                # Update heading stack
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, h_text))
                continue

            # Check if line is a table row
            if stripped.startswith("|"):
                if not in_table:
                    flush_current_block()
                    in_table = True
                current_block.append(line_str)
                continue
            else:
                if in_table:
                    in_table = False
                    flush_current_block()

            # Check empty line paragraph boundary
            if not stripped:
                flush_current_block()
                continue

            current_block.append(line_str)

        finalize_section()
        return chunks
