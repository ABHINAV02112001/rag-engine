"""Build tiny real PDFs and a picture for tests, so no test needs your documents."""

import io
import struct
import zlib
from pathlib import Path

from pypdf import PdfReader, PdfWriter


def make_picture() -> io.BytesIO:
    """A valid PNG, 20 by 20 red pixels, made by hand so that no imaging package is needed."""

    def part(kind: bytes, data: bytes) -> bytes:
        checksum = struct.pack(">I", zlib.crc32(kind + data))
        return struct.pack(">I", len(data)) + kind + data + checksum

    header = struct.pack(">IIBBBBB", 20, 20, 8, 2, 0, 0, 0)  # 8 bits a colour, red-green-blue
    rows = (b"\x00" + bytes((200, 30, 30)) * 20) * 20
    parts = part(b"IHDR", header) + part(b"IDAT", zlib.compress(rows)) + part(b"IEND", b"")
    return io.BytesIO(b"\x89PNG\r\n\x1a\n" + parts)


def make_pdf(page_texts: list[str]) -> bytes:
    """A valid PDF with one page per string. An empty string makes a page with no text."""
    n = len(page_texts)
    page_ids = [4 + 2 * i for i in range(n)]
    content_ids = [5 + 2 * i for i in range(n)]
    kids = " ".join(f"{p} 0 R" for p in page_ids)
    objects: dict[int, bytes] = {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        2: f"<< /Type /Pages /Kids [{kids}] /Count {n} >>".encode(),
        3: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    }
    for i, text in enumerate(page_texts):
        objects[page_ids[i]] = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {content_ids[i]} 0 R "
            "/Resources << /Font << /F1 3 0 R >> >> >>"
        ).encode()
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode() if text else b""
        objects[content_ids[i]] = (
            f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream"
        )

    out = bytearray(b"%PDF-1.4\n")
    offsets: dict[int, int] = {}
    for number in sorted(objects):
        offsets[number] = len(out)
        out += f"{number} 0 obj\n".encode() + objects[number] + b"\nendobj\n"
    xref_at = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for number in sorted(objects):
        out += f"{offsets[number]:010d} 00000 n \n".encode()
    trailer = f"<< /Size {len(objects) + 1} /Root 1 0 R >>"
    out += f"trailer\n{trailer}\nstartxref\n{xref_at}\n%%EOF\n".encode()
    return bytes(out)


def write_pdf(path: Path, page_texts: list[str]) -> Path:
    path.write_bytes(make_pdf(page_texts))
    return path


def write_encrypted_pdf(
    path: Path, page_texts: list[str], user_password: str = "", owner_password: str = "owner"
) -> Path:
    """An AES-256 encrypted copy. With an empty user password it still opens without one."""
    plain = path.with_suffix(".plain.pdf")
    write_pdf(plain, page_texts)
    writer = PdfWriter()
    writer.append(PdfReader(str(plain)))
    writer.encrypt(user_password=user_password, owner_password=owner_password, algorithm="AES-256")
    with path.open("wb") as f:
        writer.write(f)
    plain.unlink()
    return path


_TO_UNICODE = (
    b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap "
    b"/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def "
    b"/CMapName /Adobe-Identity-UCS def /CMapType 2 def "
    b"1 begincodespacerange <0000> <FFFF> endcodespacerange "
    b"1 beginbfrange <0003> <0061> <0020> endbfrange "
    b"endcmap CMapName currentdict /CMap defineresource pop end end"
)
_FONTS = b"/Font << /F1 3 0 R /F2 8 0 R >>"
_GLYPH_OFFSET = 29  # printable ASCII 0x20..0x7E becomes codes 0x0003..0x0061


def composite(content: str) -> str:
    """The same content drawn with /F2, a composite (Type0, Identity-H) font: every string
    becomes two-byte glyph codes in hex, as composite fonts in real filings are written. The
    codes are TrueType-style glyph numbers (character minus 29: a space is 0x0003), so their
    bytes fall in the control range that PDFDocEncoding treats specially."""
    import re

    def codes(match: re.Match) -> str:
        return "<" + "".join(f"{ord(c) - _GLYPH_OFFSET:04X}" for c in match.group(1)) + ">"

    return re.sub(r"\(([^()]*)\)", codes, content.replace("/F1 ", "/F2 "))


def make_pdf_stream(content: str, form: str | None = None) -> bytes:
    """A one-page PDF (612 x 792) drawing ``content``, a raw content stream. Font /F1 is
    Helvetica (a simple font); /F2 is a composite font (Type0, Identity-H, two-byte codes, with
    a ToUnicode map), see ``composite``. Colour space /CS1 is an ICC-based RGB space, and
    ``form``, if given, is the content of a form XObject named /Fm1."""
    objects: dict[int, bytes] = {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        2: b"<< /Type /Pages /Kids [4 0 R] /Count 1 >>",
        3: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        4: (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 5 0 R /Resources "
            b"<< "
            + _FONTS
            + b" /ColorSpace << /CS1 [/ICCBased 6 0 R] >> "
            + (b"/XObject << /Fm1 7 0 R >> " if form is not None else b"")
            + b">> >>"
        ),
    }

    def stream(data: bytes, extra: bytes = b"") -> bytes:
        return b"<< " + extra + f"/Length {len(data)} >>\nstream\n".encode() + data + b"\nendstream"

    objects[5] = stream(content.encode("latin-1"))
    objects[6] = stream(b"", b"/N 3 ")
    objects[8] = (
        b"<< /Type /Font /Subtype /Type0 /BaseFont /Fakesans /Encoding /Identity-H "
        b"/DescendantFonts [9 0 R] /ToUnicode 10 0 R >>"
    )
    objects[9] = (
        b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /Fakesans /CIDSystemInfo "
        b"<< /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> /DW 500 "
        b"/CIDToGIDMap /Identity >>"
    )
    objects[10] = stream(_TO_UNICODE)
    if form is not None:
        objects[7] = stream(
            form.encode("latin-1"),
            b"/Type /XObject /Subtype /Form /BBox [0 0 612 792] /Resources << " + _FONTS + b" >> ",
        )
    out = bytearray(b"%PDF-1.4\n")
    offsets: dict[int, int] = {}
    for number in sorted(objects):
        offsets[number] = len(out)
        out += f"{number} 0 obj\n".encode() + objects[number] + b"\nendobj\n"
    xref_at = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for number in sorted(objects):
        out += f"{offsets[number]:010d} 00000 n \n".encode()
    trailer = f"<< /Size {len(objects) + 1} /Root 1 0 R >>"
    out += f"trailer\n{trailer}\nstartxref\n{xref_at}\n%%EOF\n".encode()
    return bytes(out)
