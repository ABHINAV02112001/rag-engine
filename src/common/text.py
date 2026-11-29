"""Small text helpers shared by every way text enters the system: parsers, uploads, anything.

Keep these free of any parser-specific code, so a new parser or the upload path can reuse them.
"""


def remove_nul_characters(text: str) -> str:
    """Drop every NUL character (0x00) from the text.

    Postgres text columns cannot hold NUL, and PDF text extraction can produce it for glyphs it
    cannot map (checkbox symbols, or ligatures such as "ti" in some fonts). This cleanup exists
    only so that the text can be stored. It is not a quality improvement: a word that lost a
    ligature stays broken ("effecve" for "effective"). Text without a NUL is returned unchanged.
    """
    return text.replace("\x00", "") if "\x00" in text else text
