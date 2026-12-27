from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TokenRequest:
    text: str
    original: str
    position: int
    context: str
    token_info: Any


@dataclass(frozen=True)
class TokenRequestError:
    index: int
    token_info: Any
    code: str
    message: str


@dataclass(frozen=True)
class PredictionRequest:
    request_id: str | None
    context: str
    model_version: str | int | None
    tokens: list[TokenRequest | TokenRequestError]


class ProtocolError(ValueError):
    def __init__(self, code: str, message: str, request_id: str | None = None):
        super().__init__(message)
        self.code = code
        self.request_id = request_id


def _reject_nonstandard_constant(value: str):
    raise ValueError(f"Invalid JSON numeric constant: {value}")


def parse_json_line(line: str) -> dict[str, Any]:
    try:
        request = json.loads(line, parse_constant=_reject_nonstandard_constant)
    except (json.JSONDecodeError, ValueError) as error:
        raise ProtocolError("invalid_json", f"Invalid JSON request: {error}") from error
    if not isinstance(request, dict):
        raise ProtocolError("invalid_request", "Request must be a JSON object.")
    return request


def _parse_request_id(request: dict[str, Any]) -> str | None:
    request_id = request.get("request_id")
    if request_id is None:
        return None
    if not isinstance(request_id, str) or not request_id.strip():
        raise ProtocolError(
            "invalid_request_id",
            "request_id must be a non-empty string when provided.",
        )
    return request_id


def _parse_model_version(request: dict[str, Any], request_id: str | None):
    model_version = request.get("model_version")
    if model_version is None:
        return None
    if isinstance(model_version, bool) or not isinstance(model_version, (str, int)):
        raise ProtocolError(
            "invalid_model_version",
            "model_version must be a string or integer.",
            request_id,
        )
    return model_version


def _normalize_token(
    item: Any,
    index: int,
    default_context: str,
) -> TokenRequest | TokenRequestError:
    if isinstance(item, str):
        token_text = item
        original = item
        position = index
        context = default_context
    elif isinstance(item, dict):
        token_text = item.get("text", item.get("token"))
        original = item.get("original", token_text)
        position = item.get("position", index)
        context = item.get("context", default_context)

        if not isinstance(token_text, str):
            return TokenRequestError(
                index,
                item,
                "invalid_token",
                "Token object must contain a string 'text' or 'token'.",
            )
        if not isinstance(original, str):
            return TokenRequestError(
                index,
                item,
                "invalid_token",
                "Token 'original' must be a string when provided.",
            )
        if (
            isinstance(position, bool)
            or not isinstance(position, int)
            or position < 0
        ):
            return TokenRequestError(
                index,
                item,
                "invalid_token",
                "Token position must be a non-negative integer.",
            )
        if not isinstance(context, str):
            return TokenRequestError(
                index,
                item,
                "invalid_token",
                "Token context must be a string.",
            )
    else:
        return TokenRequestError(
            index,
            item,
            "invalid_token",
            "Each token must be a string or token object.",
        )

    return TokenRequest(
        text=token_text,
        original=original,
        position=position,
        context=context,
        token_info=item,
    )


def parse_prediction_request(request: dict[str, Any]) -> PredictionRequest:
    request_id = _parse_request_id(request)
    model_version = _parse_model_version(request, request_id)

    text = request.get("text")
    legacy_context = request.get("context", "")
    if text is not None and not isinstance(text, str):
        raise ProtocolError("invalid_text", "text must be a string.", request_id)
    if not isinstance(legacy_context, str):
        raise ProtocolError("invalid_context", "context must be a string.", request_id)
    context = text if text is not None else legacy_context

    tokens = request.get("tokens")
    if not isinstance(tokens, list):
        raise ProtocolError(
            "invalid_tokens",
            "tokens must be an array.",
            request_id,
        )

    return PredictionRequest(
        request_id=request_id,
        context=context,
        model_version=model_version,
        tokens=[
            _normalize_token(item, index, context)
            for index, item in enumerate(tokens)
        ],
    )


def error_response(
    request_id: str | None,
    model_version: int | None,
    code: str,
    message: str,
) -> dict[str, Any]:
    return {
        "request_id": request_id,
        "model_version": model_version,
        "status": "error",
        "predictions": [],
        "results": [],
        "errors": [{"code": code, "message": message}],
        "error": {"code": code, "message": message},
    }


def serialize_response(response: dict[str, Any]) -> str:
    return json.dumps(
        response,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
