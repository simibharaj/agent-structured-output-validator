"""
LLM structured-output validation with automatic retries.

Takes free-text model output, extracts a JSON object, validates it against a
typed schema (Pydantic v2), and, if it fails, asks the model again with the
exact validation errors so it can correct itself.
"""

import json
from math import isfinite
from typing import Annotated, Callable, List, Literal, Optional, Type, TypeVar

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError


ModelT = TypeVar("ModelT", bound=BaseModel)
NonBlankStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class DiscoveryProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    client_id: NonBlankStr = Field(..., description="Anonymized internal id")
    target_retirement_age: int = Field(..., ge=45, le=85)
    monthly_income_needed: float = Field(..., gt=0)
    existing_accounts: List[NonBlankStr] = Field(default_factory=list)
    risk_assessment: Literal["Conservative", "Moderate", "Aggressive"]
    notes: Optional[str] = None


class MeetingActionItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task: NonBlankStr
    owner: Optional[str] = None


class MeetingNotes(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: NonBlankStr
    attendees: List[NonBlankStr] = Field(default_factory=list)
    decisions: List[NonBlankStr] = Field(default_factory=list)
    action_items: List[MeetingActionItem] = Field(default_factory=list)


class DuplicateJSONKeyError(ValueError):
    """Raised when an object repeats a member name."""


def _reject_duplicate_keys(pairs):
    """Build JSON objects while rejecting repeated member names."""
    result = {}
    for key, value in pairs:
        if key in result:
            # The key is untrusted model output; never copy it into retry prompts.
            raise DuplicateJSONKeyError("duplicate JSON object key")
        result[key] = value
    return result


def _parse_finite_float(value: str) -> float:
    """Reject numbers that overflow the finite range of Python floats."""
    number = float(value)
    if not isfinite(number):
        raise ValueError("non-finite JSON number is not allowed")
    return number


def _reject_non_finite_constant(value: str) -> None:
    """Reject Python's non-standard NaN and Infinity JSON extensions."""
    raise ValueError(f"non-finite JSON number is not allowed: {value}")


def _matching_container_end(text: str, start: int) -> Optional[int]:
    """Return the end of a balanced object or array, ignoring quoted delimiters."""
    closing_for = {"{": "}", "[": "]"}
    stack = []
    in_string = False
    escaped = False

    for index in range(start, len(text)):
        character = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            continue

        if character == '"':
            in_string = True
        elif character in closing_for:
            stack.append(closing_for[character])
        elif character in "}]":
            if not stack or stack.pop() != character:
                return None
            if not stack:
                return index + 1

    return None


def _extract_json_object(text: str) -> dict:
    """Find the first JSON object in chatter and reject arrays as a whole."""
    decoder = json.JSONDecoder(
        object_pairs_hook=_reject_duplicate_keys,
        parse_float=_parse_finite_float,
        parse_constant=_reject_non_finite_constant,
    )
    last_decode_error: json.JSONDecodeError | None = None
    start = 0

    while True:
        object_start = text.find("{", start)
        array_start = text.find("[", start)
        candidates = [position for position in (object_start, array_start) if position != -1]
        if not candidates:
            break
        start = min(candidates)

        if text[start] == "[":
            item_start = start + 1
            while item_start < len(text) and text[item_start].isspace():
                item_start += 1
            if item_start == len(text):
                start += 1
                continue

            next_char = text[item_start]
            is_json_value_start = (
                next_char in '{["]tfn'
                or next_char == "-"
                or next_char.isdigit()
            )
            if not is_json_value_start:
                start += 1
                continue

        try:
            value, end = decoder.raw_decode(text, start)
        except DuplicateJSONKeyError:
            raise
        except json.JSONDecodeError as error:
            if last_decode_error is None:
                last_decode_error = error
            candidate_end = _matching_container_end(text, start)
            if candidate_end is None:
                break
            start = candidate_end
            continue

        if isinstance(value, list):
            raise ValueError("expected a JSON object, got an array")
        if isinstance(value, dict):
            return value
        start = end

    if last_decode_error is not None:
        raise last_decode_error
    raise ValueError("no JSON object found in model output")


def extract_json(raw: str) -> dict:
    """Pulls a JSON object out of text and rejects top-level JSON arrays."""
    return _extract_json_object(raw.strip())


def parse_output(raw: str, model: Type[ModelT], strict: bool = False) -> ModelT:
    """Extract JSON and validate it; strict mode rejects Pydantic type coercion."""
    return model.model_validate(extract_json(raw), strict=strict)


def parse_profile(raw: str, strict: bool = False) -> DiscoveryProfile:
    """Backward-compatible parser for the original discovery-profile example."""
    return parse_output(raw, DiscoveryProfile, strict=strict)


def _format_validation_errors(error: ValidationError) -> str:
    """Describe invalid fields without copying their supplied values into logs or prompts."""
    details = []
    for item in error.errors(include_input=False, include_context=False, include_url=False):
        parts = item.get("loc", ())
        if item.get("type") == "extra_forbidden":
            # The final location is an untrusted property name from model output.
            location = ".".join(str(part) for part in parts[:-1]) or "input"
            details.append(f"{location}: unexpected extra field")
            continue
        location = ".".join(str(part) for part in parts) or "input"
        details.append(f"{location}: {item['msg']}")
    return "; ".join(details) or "validation failed"


def extract_with_retries(
    call_llm: Callable[[str], str],
    prompt: str,
    max_attempts: int = 3,
    model: Type[ModelT] = DiscoveryProfile,
    include_schema: bool = True,
    strict: bool = False,
) -> ModelT:
    """
    call_llm: function taking a prompt string and returning the model's text.
    model: Pydantic model to validate; defaults to DiscoveryProfile for compatibility.
    On failure, re-prompts with the specific errors. Raises after max_attempts.
    include_schema: when True, the retry prompt also carries the model's JSON Schema,
    so the model sees field names, types and allowed values, not only the errors.
    strict: when True, reject values that Pydantic would otherwise coerce to the target type.
    """
    if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts < 1:
        raise ValueError("max_attempts must be a positive integer")
    schema_hint = ""
    if include_schema:
        schema_hint = "\nTarget JSON Schema:\n" + json.dumps(
            model.model_json_schema(), separators=(",", ":"), sort_keys=True
        ) + "\n"
    current = prompt
    last_error = ""
    for _ in range(max_attempts):
        raw = call_llm(current)
        try:
            return parse_output(raw, model, strict=strict)
        except (ValueError, ValidationError) as err:  # JSONDecodeError is a ValueError
            last_error = _format_validation_errors(err) if isinstance(err, ValidationError) else str(err)
            current = (
                f"{prompt}\n\nYour previous answer was invalid:\n{last_error}\n"
                f"{schema_hint}"
                "Return ONLY a corrected JSON object matching the schema."
            )
    raise RuntimeError(f"failed after {max_attempts} attempts: {last_error}")


SCHEMAS = {"profile": DiscoveryProfile, "meeting": MeetingNotes}


def main(argv=None, stdin=None) -> int:
    """Validate saved model output from a file or stdin; with no input, print the demo."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="Extract and validate a JSON object from saved LLM output."
    )
    parser.add_argument("input", nargs="?", help="text file with model output, or - for stdin")
    parser.add_argument("--schema", choices=sorted(SCHEMAS), default="profile")
    parser.add_argument(
        "--strict", action="store_true", help="reject values that require type coercion"
    )
    args = parser.parse_args(argv)

    if args.input is None:
        good = '```json\n{"client_id":"usr_demo","target_retirement_age":62,"monthly_income_needed":4500,' \
               '"existing_accounts":["Traditional IRA"],"risk_assessment":"Moderate"}\n```'
        print(parse_profile(good, strict=args.strict).model_dump_json(indent=2))
        return 0

    try:
        if args.input == "-":
            raw = (stdin or sys.stdin).read()
        else:
            with open(args.input, encoding="utf-8") as source:
                raw = source.read()
    except OSError as error:
        print(f"error: could not read input ({type(error).__name__})", file=sys.stderr)
        return 2

    try:
        result = parse_output(raw, SCHEMAS[args.schema], strict=args.strict)
    except ValidationError as error:
        print(f"invalid: {_format_validation_errors(error)}", file=sys.stderr)
        return 1
    except ValueError as error:
        print(f"invalid: {error}", file=sys.stderr)
        return 1
    print(result.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
