"""Shared text normalization and feature-document construction."""

from __future__ import annotations

from dataclasses import dataclass
import re
import string
from urllib.parse import urlsplit


PREPROCESSING_VERSION = 2

_URL = re.compile(r"(?i)(?:https?://|www\.)[^\s<>\"']+")
_WINDOWS_PATH = re.compile(r"(?:[A-Za-z]:[\\/]|\\\\)[^\s<>\"']+")
_EMAIL = re.compile(
    r"[A-Z0-9.!#$%&'*+/=?^_`{|}~-]+@"
    r"[A-Z0-9](?:[A-Z0-9-]*[A-Z0-9])?"
    r"(?:\.[A-Z0-9](?:[A-Z0-9-]*[A-Z0-9])?)+",
    re.IGNORECASE,
)
_DATE_TIME = re.compile(
    r"(?:[0-9]{4}-[0-9]{2}-[0-9]{2}|[0-9]{1,2}/[0-9]{1,2}/[0-9]{4}|"
    r"[0-9]{1,2}:[0-9]{2}(?::[0-9]{2})?(?:[AaPp][Mm])?)"
)
_FILENAME = re.compile(
    r"[\w-]+(?:\.[\w-]+)*\."
    r"(?:txt|pdf|doc|docx|xls|xlsx|csv|json|xml|html|css|js|ts|rs|py|"
    r"java|md|log|jpg|jpeg|png|gif|exe|dll|zip)\b",
    re.IGNORECASE,
)
_DOMAIN = re.compile(
    r"(?:[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?\.)+[A-Z]{2,}",
    re.IGNORECASE,
)
_NUMBER = re.compile(r"[+-]?[0-9]+(?:\.[0-9]+)?")


@dataclass(frozen=True)
class TextToken:
    original: str
    normalized: str
    token_type: str
    start_index: int
    end_index: int
    start_char: int
    end_char: int


def normalize_text(text: str) -> str:
    return text.lower()


def normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def _trim_entity_punctuation(text: str, start: int, end: int) -> int:
    while end > start:
        char = text[end - 1]
        if char in ".,!?:;":
            end -= 1
        elif char in ")]}":
            opening = {")": "(", "]": "[", "}": "{"}[char]
            if text[start:end].count(char) > text[start:end].count(opening):
                end -= 1
            else:
                break
        else:
            break
    return end


def _is_valid_date_time(value: str) -> bool:
    date_match = re.fullmatch(r"([0-9]{4})-([0-9]{2})-([0-9]{2})", value)
    if date_match:
        year, month, day = map(int, date_match.groups())
        return year > 0 and 1 <= month <= 12 and 1 <= day <= 31

    date_match = re.fullmatch(r"([0-9]{1,2})/([0-9]{1,2})/([0-9]{4})", value)
    if date_match:
        month, day, year = map(int, date_match.groups())
        return year > 0 and 1 <= month <= 12 and 1 <= day <= 31

    time_match = re.fullmatch(
        r"([0-9]{1,2}):([0-9]{2})(?::([0-9]{2}))?([AaPp][Mm])?", value
    )
    if not time_match:
        return False
    hour, minute, second, meridiem = time_match.groups()
    hour_value, minute_value = int(hour), int(minute)
    second_valid = second is None or int(second) <= 59
    hour_valid = 1 <= hour_value <= 12 if meridiem else hour_value <= 23
    return hour_valid and minute_value <= 59 and second_valid


def _is_combining_mark(char: str) -> bool:
    codepoint = ord(char)
    return any(
        start <= codepoint <= end
        for start, end in (
            (0x0300, 0x036F),
            (0x1AB0, 0x1AFF),
            (0x1DC0, 0x1DFF),
            (0x20D0, 0x20FF),
            (0xFE20, 0xFE2F),
        )
    )


def _is_word_char(char: str) -> bool:
    return char.isalnum() or char == "_" or _is_combining_mark(char)


def _quoted_end(text: str, start: int) -> int:
    quote = text[start]
    escaped = False
    for index in range(start + 1, len(text)):
        char = text[index]
        if char == quote and not escaped:
            return index + 1
        escaped = char == "\\" and not escaped
    return len(text)


def _valid_url(value: str) -> bool:
    candidate = value if "://" in value else f"//{value}"
    return bool(urlsplit(candidate).hostname)


def _valid_windows_path(value: str) -> bool:
    if re.match(r"^[A-Za-z]:[\\/]", value):
        return len(value) > 3
    return value.startswith(("\\\\", "//")) and any(
        char in "\\/" for char in value[2:]
    )


def _matches(pattern: re.Pattern[str], text: str, start: int) -> re.Match[str] | None:
    return pattern.match(text, start)


def tokenize_text(text: str) -> list[TextToken]:
    byte_offsets = [0]
    for char in text:
        byte_offsets.append(byte_offsets[-1] + len(char.encode("utf-8")))

    result: list[TextToken] = []
    index = 0
    while index < len(text):
        if text[index].isspace():
            index += 1
            continue

        start = index
        value: str | None = None
        token_type: str | None = None

        if text[index] in "\"'":
            index = _quoted_end(text, index)
            value = text[start:index]
            token_type = "QuotedPhrase"
        else:
            for pattern, kind in (
                (_URL, "Url"),
                (_WINDOWS_PATH, "WindowsPath"),
                (_EMAIL, "EmailAddress"),
                (_DATE_TIME, "DateTime"),
                (_FILENAME, "FileName"),
                (_DOMAIN, "Domain"),
                (_NUMBER, "Number"),
            ):
                match = _matches(pattern, text, index)
                if match is None:
                    continue
                candidate = match.group(0)
                candidate_end = match.end()
                if kind in ("Url", "WindowsPath"):
                    candidate_end = _trim_entity_punctuation(
                        text, start, candidate_end
                    )
                    candidate = text[start:candidate_end]
                    if kind == "Url" and not _valid_url(candidate):
                        continue
                    if kind == "WindowsPath" and not _valid_windows_path(candidate):
                        continue
                elif kind == "DateTime" and not _is_valid_date_time(candidate):
                    continue
                value = candidate
                token_type = kind
                index = candidate_end
                break

            if value is None:
                if _is_word_char(text[index]):
                    index += 1
                    while index < len(text):
                        if _is_word_char(text[index]):
                            index += 1
                        else:
                            break
                    value = text[start:index]
                    token_type = "Word"
                else:
                    index += 1
                    value = text[start:index]
                    token_type = (
                        "Punctuation"
                        if value.isascii() and value in string.punctuation
                        else "SpecialCharacter"
                    )

        result.append(
            TextToken(
                original=value,
                normalized=normalize_text(value),
                token_type=token_type,
                start_index=byte_offsets[start],
                end_index=byte_offsets[index],
                start_char=start,
                end_char=index,
            )
        )
    return result


def _case_pattern(token: str) -> str:
    return "".join(
        "U" if char.isupper()
        else "L" if char.islower()
        else "D" if char.isascii() and char.isdigit()
        else "_" if char == "_"
        else "S"
        for char in token
    )


def _numeric_pattern(token: str) -> str:
    if not any(char.isnumeric() for char in token):
        return "none"
    if token.isascii() and token.isdigit():
        return "integer"
    if _NUMBER.fullmatch(token):
        return "decimal_or_signed"
    if ":" in token:
        return "time_or_colon"
    if "-" in token or "/" in token:
        return "date_or_path"
    return "mixed"


def _symbol_pattern(token: str) -> str:
    return "_".join(
        f"U+{ord(char):04X}"
        for char in token
        if not char.isalnum() and char != "_"
    )


def _word_length_bucket(length: int) -> str:
    if length == 0:
        return "empty"
    if length <= 4:
        return "short"
    if length <= 8:
        return "medium"
    if length <= 16:
        return "long"
    return "very_long"


def build_feature_document(token: str, context: str) -> str:
    normalized = normalize_text(token)
    token_type = next(
        (
            item.token_type
            for item in tokenize_text(token)
            if item.original == token
        ),
        "Unknown",
    )
    context_tokens = tokenize_text(context)
    context_words = [
        item
        for item in context_tokens
        if item.token_type not in ("Punctuation", "SpecialCharacter")
    ]
    target_position = next(
        (
            index
            for index, item in enumerate(context_words)
            if item.normalized == normalized
        ),
        None,
    )
    chars = list(token)
    normalized_chars = list(normalized)
    features = [
        f"TOKEN_UNIGRAM={normalized}",
        f"TOKEN_ORIGINAL={token}",
        f"TOKEN_TYPE={token_type}",
        f"TOKEN_CASE_PATTERN={_case_pattern(token)}",
        f"TOKEN_NUMERIC_PATTERN={_numeric_pattern(token)}",
        f"TOKEN_SYMBOL_PATTERN={_symbol_pattern(token)}",
        f"WORD_LENGTH={len(chars)}",
        f"WORD_LENGTH_BUCKET={_word_length_bucket(len(chars))}",
        f"CONTEXT={normalize_whitespace(normalize_text(context))}",
        f"CONTEXT_ORIGINAL={normalize_whitespace(context)}",
    ]
    quoted = token_type == "QuotedPhrase" or (
        len(token) >= 2 and token[0] == token[-1] and token[0] in "\"'"
    )
    features.append(f"CONTEXT_QUOTED={str(quoted).lower()}")

    for width in range(1, 5):
        if len(chars) >= width:
            features.extend(
                (
                    f"PREFIX_{width}={''.join(chars[:width])}",
                    f"SUFFIX_{width}={''.join(chars[-width:])}",
                )
            )
    for width in range(2, 5):
        features.extend(
            f"TOKEN_CHAR_{width}={''.join(normalized_chars[start:start + width])}"
            for start in range(max(0, len(normalized_chars) - width + 1))
        )
    for width in range(1, 5):
        if len(normalized_chars) >= width:
            features.extend(
                (
                    f"PREFIX_NORMALIZED_{width}="
                    f"{''.join(normalized_chars[:width])}",
                    f"SUFFIX_NORMALIZED_{width}="
                    f"{''.join(normalized_chars[-width:])}",
                )
            )
    for width in range(2, 5):
        features.extend(
            f"TOKEN_CHAR_CASE_{width}={''.join(chars[start:start + width])}"
            for start in range(max(0, len(chars) - width + 1))
        )

    features.extend(
        f"CONTEXT_UNIGRAM={item.normalized}" for item in context_words
    )
    features.extend(
        f"CONTEXT_BIGRAM={left.normalized}|{right.normalized}"
        for left, right in zip(context_words, context_words[1:])
    )
    features.extend(
        "CONTEXT_TRIGRAM="
        f"{context_words[index].normalized}|"
        f"{context_words[index + 1].normalized}|"
        f"{context_words[index + 2].normalized}"
        for index in range(max(0, len(context_words) - 2))
    )

    if target_position is None:
        features.extend(
            (
                "CONTEXT_PREVIOUS=<BOS>",
                "CONTEXT_NEXT=<EOS>",
                "CONTEXT_POSITION=unknown",
            )
        )
    else:
        previous = (
            context_words[target_position - 1]
            if target_position > 0
            else None
        )
        following = (
            context_words[target_position + 1]
            if target_position + 1 < len(context_words)
            else None
        )
        previous_text = previous.normalized if previous else "<BOS>"
        next_text = following.normalized if following else "<EOS>"
        previous_type = previous.token_type if previous else "Boundary"
        next_type = following.token_type if following else "Boundary"
        features.extend(
            (
                f"CONTEXT_PREVIOUS={previous_text}",
                f"CONTEXT_NEXT={next_text}",
                f"CONTEXT_POSITION={target_position}/{len(context_words)}",
                f"CONTEXT_PREV_TYPE={previous_type}",
                f"CONTEXT_NEXT_TYPE={next_type}",
                f"CONTEXT_RELATION={previous_type}|{token_type}|{next_type}",
                f"CONTEXT_PREV_BIGRAM={previous_text}|{normalized}",
                f"CONTEXT_NEXT_BIGRAM={normalized}|{next_text}",
            )
        )
        nearby_start = max(0, target_position - 2)
        nearby_end = min(len(context_words), target_position + 3)
        nearby = "|".join(
            item.normalized
            for item in context_words[nearby_start:nearby_end]
        )
        features.append(f"CONTEXT_NEARBY={nearby}")

    return " ".join(features)


def model_input(
    token: str,
    context: str,
    metadata: dict,
    model: object | None = None,
) -> str:
    version = getattr(model, "preprocessing_version", None)
    if version is None:
        version = metadata.get("preprocessing_version")
    if version == PREPROCESSING_VERSION:
        return build_feature_document(token, context)
    return f"TOKEN {token} CONTEXT {context}"
