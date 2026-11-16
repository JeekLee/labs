"""Narrow grade normalization with exact original-text boundary mapping.

No global Unicode normalization: identifiers and unrelated Roman numerals are preserved.
"""
from dataclasses import dataclass
import re

GRADE_POLICY = 'roman-grade-ascii-v1'
GRADE_ASCII = {'Ⅰ': 'I', 'Ⅱ': 'II', 'Ⅲ': 'III', 'ⅰ': 'I', 'ⅱ': 'II', 'ⅲ': 'III'}
GRADE_PATTERN = re.compile(r'(?<![A-Za-z0-9\u2160-\u217f])([ⅠⅡⅢⅰⅱⅲ])(?=급)')


@dataclass(frozen=True)
class GradeText:
    original: str
    text: str
    # A None boundary is inside an expanded Roman numeral, never a source boundary.
    to_original: tuple[int | None, ...]
    to_normalized: tuple[int, ...]

    def original_span(self, start: int, end: int) -> tuple[int, int]:
        if not 0 <= start <= end <= len(self.text):
            raise ValueError('Normalized span is out of range')
        a, b = self.to_original[start], self.to_original[end]
        if a is None or b is None:
            raise ValueError('Span cuts through an expanded grade numeral')
        return a, b

    def normalized_span(self, start: int, end: int) -> tuple[int, int]:
        if not 0 <= start <= end <= len(self.original):
            raise ValueError('Original span is out of range')
        return self.to_normalized[start], self.to_normalized[end]

    def surface(self, start: int, end: int) -> str:
        a, b = self.original_span(start, end)
        return self.original[a:b]

    def restore_surface(self, value: str) -> str:
        """Fallback for values without spans; ambiguous original surfaces are rejected."""
        if not value:
            return value
        surfaces = set()
        for match in re.finditer(re.escape(value), self.text):
            try:
                surfaces.add(self.surface(*match.span()))
            except ValueError:
                continue
        if len(surfaces) > 1:
            raise ValueError(f'Ambiguous original surface without offsets: {value!r}')
        return next(iter(surfaces)) if surfaces else value


def normalize_grades(text: str) -> GradeText:
    replacements = {m.start(): GRADE_ASCII[m.group(1)] for m in GRADE_PATTERN.finditer(text)}
    parts, back, forward = [], [0], [0]
    for i, char in enumerate(text):
        replacement = replacements.get(i, char)
        parts.append(replacement)
        back.extend([None] * (len(replacement) - 1) + [i + 1])
        forward.append(len(back) - 1)
    return GradeText(text, ''.join(parts), tuple(back), tuple(forward))


def restore_records(mapped: GradeText, fields: dict, spec) -> dict:
    """Return plain record values; choices use schema spelling, spans use source spelling."""
    result = {}
    for field in spec.fields:
        if field.name not in fields:
            continue
        inverse = {normalize_grades(c).text: c for c in field.choices or ()}
        if len(inverse) != len(field.choices or ()):
            raise ValueError(f'Grade normalization collides in choices: {field.name}')

        def restore(value):
            surface = value.get('text') if isinstance(value, dict) else value
            if not isinstance(surface, str):
                return surface
            if field.choices:
                return inverse.get(surface, surface)
            if isinstance(value, dict) and 'start' in value and 'end' in value:
                # Some decoders trim whitespace from the surface; align within that span.
                a, b = value['start'], value['end']
                fragment = mapped.text[a:b]
                if fragment != surface:
                    offset = fragment.find(surface)
                    if offset < 0:
                        raise ValueError('Decoded record text does not match its span')
                    a, b = a + offset, a + offset + len(surface)
                return mapped.surface(a, b)
            return mapped.restore_surface(surface)

        value = fields[field.name]
        restored = [restore(v) for v in value] if isinstance(value, list) else restore(value)
        if restored not in (None, '', []):
            result[field.name] = restored
    return result
