"""Document conversion (Docling) and chunking.

Docling and torch are imported lazily: they are heavy and only needed when a
document is actually processed. All functions here are blocking and must be
called from a worker thread (``run_in_threadpool`` / ``asyncio.to_thread``).
"""

from __future__ import annotations

import io
import mimetypes
import threading
from dataclasses import dataclass
from typing import Any, Literal

PdfBackend = Literal["pypdfium", "docling_parse_v4"]

_converters: dict[tuple[bool, bool, str], Any] = {}
_converters_lock = threading.Lock()
# Docling converters are not guaranteed to be thread-safe: serialize use.
_convert_lock = threading.Lock()


@dataclass
class UploadedDocument:
    name: str
    data: bytes


def get_converter(do_ocr: bool, do_table_structure: bool, pdf_backend: PdfBackend = "pypdfium"):
    key = (do_ocr, do_table_structure, pdf_backend)
    with _converters_lock:
        if key in _converters:
            return _converters[key]

        from docling.backend.docling_parse_v4_backend import DoclingParseV4DocumentBackend
        from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.document_converter import DocumentConverter, PdfFormatOption

        pdf_options = PdfPipelineOptions()
        pdf_options.do_ocr = do_ocr
        pdf_options.do_table_structure = do_table_structure
        backend = (
            DoclingParseV4DocumentBackend
            if pdf_backend == "docling_parse_v4"
            else PyPdfiumDocumentBackend
        )
        converter = DocumentConverter(
            allowed_formats=[
                InputFormat.PDF,
                InputFormat.HTML,
                InputFormat.MD,
                InputFormat.DOCX,
                InputFormat.XLSX,
            ],
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_options, backend=backend)
            },
        )
        _converters[key] = converter
        return converter


def convert(doc: UploadedDocument, converter) -> Any:
    """Convert one document and return the Docling ``ConversionResult``."""
    from docling.datamodel.base_models import DocumentStream

    with _convert_lock:
        return converter.convert(source=DocumentStream(name=doc.name, stream=io.BytesIO(doc.data)))


def to_markdown(doc: UploadedDocument) -> str:
    """Convert a document to Markdown, used as inline chat context."""
    converter = get_converter(do_ocr=False, do_table_structure=True)
    return convert(doc, converter).document.export_to_markdown()


def chunk(result: Any) -> list[dict[str, Any]]:
    """Split a converted document into contextualized chunks ready for embedding."""
    from docling.chunking import HybridChunker

    chunker = HybridChunker()
    chunks: list[dict[str, Any]] = []
    for i, ch in enumerate(chunker.chunk(dl_doc=result.document)):
        origin = ch.meta.origin
        document_id = f"{origin.filename}_{origin.binary_hash}"
        chunk_id = f"{document_id}_chunk_{i}"
        chunks.append(
            {
                "chunk_id": chunk_id,
                "content": chunker.contextualize(chunk=ch),
                "metadata": {
                    "name": origin.filename,
                    "uri": origin.uri or origin.filename or "",
                    "headings": " > ".join(ch.meta.headings) if ch.meta.headings else "",
                    "captions": ", ".join(ch.meta.captions) if ch.meta.captions else "",
                    "mimetype": origin.mimetype or mimetypes.guess_type(origin.filename)[0],
                    "document_id": document_id,
                    "chunk_id": chunk_id,
                },
                "chunk_metadata": {
                    "document_id": document_id,
                    "chunk_id": chunk_id,
                    "source": origin.filename,
                },
            }
        )
    return chunks
