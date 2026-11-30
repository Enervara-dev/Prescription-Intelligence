"""
services/openrouter_extraction.py
---------------------------------
LLM-based prescription extraction using OpenRouter (an OpenAI-compatible
gateway in front of many underlying model providers) -- replaces the
Vision-OCR + Postgres-catalog-matching pipeline in the live request path
(see app/api/v1/endpoints/prescriptions.py). The configured model reads the
prescription image(s) directly and returns already-structured medicine
data. There is no catalog cross-reference, fuzzy matching, or
confidence-gating against a known-medicines table involved at all: the
model's own extraction is the final answer, per explicit instruction.

The catalog-matching code this replaces (app/services/medicine_resolver.py,
app/services/extraction/__init__.py, app/services/ocr_service.py,
app/services/enervara_extraction_adapter.py) is left in place, fully tested,
and importable -- just no longer called from the request path. See those
modules if this needs to be reverted or run alongside OpenRouter later.

Output is mapped directly into this service's EXISTING response schemas
(app/schemas/extract.py, app/schemas/prescription.py), so neither Enervara's
/extract contract nor this service's own /process response shape changes --
only how the data inside them gets produced.
"""

import base64
import io
import json
import logging
import re
import time
from typing import List, Optional

from openai import OpenAI
from PIL import Image
from pydantic import BaseModel, Field, ValidationError

from app.core.config import settings
from app.schemas.extract import MedicationOut, PrescriptionExtractionOut, PrescriptionMetadataOut

logger = logging.getLogger(__name__)

_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Bounded retry for the OpenRouter call itself -- covers a transient network
# blip or a momentary provider hiccup, not a permanent misconfiguration.
# Worst-case latency budget is deliberately kept well under Enervara's own
# hard deadline for the whole /extract call (RX_PROCESSING_TIMEOUT_MS,
# default 90s in prod_app/backend/src/prescriptions/processing/
# httpProcessingService.ts, via AbortSignal.timeout -- a total-elapsed-time
# deadline, not an idle-connection timeout, so it fires regardless of
# whether the response arrives all at once or streamed). A retry does not
# reduce latency for a call that's merely slow rather than failing outright
# -- it can only make total latency worse -- so this stays at a single
# attempt, not more: retrying a call that needs more time to begin with
# just repeats the same wait. (This mirrors the Gemini-direct behavior this
# module replaced, verified against a real request before settling there.)
_MAX_OPENROUTER_ATTEMPTS = 1
_OPENROUTER_RETRY_BACKOFF_SECONDS = ()  # no retry -- see above
_OPENROUTER_REQUEST_TIMEOUT_SECONDS = 75.0
# Caps worst-case generation time/cost and gives a second, independent
# bound alongside the request timeout above. Generous enough for a page
# with many medicines plus the full_text transcription; not unlimited.
_OPENROUTER_MAX_OUTPUT_TOKENS = 8192
# Long-edge cap before sending to the model. A modern phone photo is often
# 3000-4000px+ on the long edge (several MB) -- full resolution buys
# nothing for OCR-quality text legibility beyond this, but directly adds to
# upload time and the provider's own processing time. 2048px keeps text
# easily legible (well above what a genuinely low-quality/blurry source
# needs) while cutting typical upload size substantially.
_OPENROUTER_MAX_IMAGE_DIMENSION = 2048


class OpenRouterProviderError(Exception):
    """
    Raised when OpenRouter could not be reached/used after retries were
    exhausted, or returned a response that couldn't be parsed as valid
    structured output. Distinct from:
      - a successful call that simply found no medicines on the page (not
        an error -- an empty `medications` list), and
      - a permanent configuration problem (missing API key), which is
        never retried and raises EnvironmentError immediately.
    Callers (see app/api/v1/endpoints/prescriptions.py) catch this
    specifically to return a distinct "extraction service unavailable, try
    again" response instead of a generic failure message -- mirrors the
    OCRProviderError pattern this replaces in the request path (see
    app/services/ocr_service.py, kept for reference/rollback).
    """


# ---------------------------------------------------------------------------
# Model-facing structured output schema. Deliberately a separate set of
# models from schemas/extract.py's wire contract (MedicationOut etc.) -- the
# prompt/response shape should be free to evolve independently of the wire
# contract's stability guarantees; _to_extraction_out()/_to_process_medicines()
# below do the mapping between the two.
# ---------------------------------------------------------------------------

class _OpenRouterMedication(BaseModel):
    name: str = Field(description="The medicine's name exactly as printed or written on the label.")
    generic_name: Optional[str] = Field(
        default=None,
        description="Generic/INN name, ONLY if explicitly printed (e.g. on a composition line) -- never guessed from the brand name.",
    )
    strength: Optional[str] = Field(default=None, description="e.g. '650mg', '500mg/5ml' -- exactly as stated.")
    form: Optional[str] = Field(
        default=None,
        description="One of TABLET, CAPSULE, SYRUP, INJECTION, DROPS, CREAM, OINTMENT, GEL, SPRAY, SUSPENSION, OTHER -- only if clearly stated or unambiguous from context (e.g. 'TAB.' prefix).",
    )
    route: Optional[str] = Field(
        default=None,
        description="One of ORAL, TOPICAL, INJECTION, INHALED, OPHTHALMIC, NASAL, OTHER -- only if clearly stated or unambiguous.",
    )
    dosage: Optional[str] = Field(
        default=None,
        description="How much to take PER ADMINISTRATION, e.g. '1 tablet'. This is NOT a total quantity to dispense -- a 'Total: 8 Tab' style note is a total, not a dosage; leave this null if only a total is stated.",
    )
    frequency: Optional[str] = Field(
        default=None,
        description=(
            "How often, described by WHICH TIMES OF DAY carry a nonzero dose -- e.g. "
            "'Twice Daily (Morning, Night)', 'Thrice Daily (Morning, Afternoon, Night)', "
            "'Once Daily (Night)'. For a dash/slash-separated dose pattern (e.g. '1-0-1', "
            "'1-1-1', '0-0-1', '1/2-0-1'), count ONLY the nonzero positions -- '0' means "
            "no dose at that time, it is not a third or fourth dose. See the Indian "
            "prescription conventions section of your instructions for full worked "
            "examples. Never report a meal-timing note (After Food, Before Food, etc.) "
            "as the frequency -- that belongs in `timing`; still report the actual "
            "frequency here even when a timing note is also present."
        ),
    )
    timing: Optional[str] = Field(
        default=None,
        description="Relative to meals, e.g. 'After Food', 'Before Food', 'Empty Stomach', 'Bedtime' -- distinct from frequency (how many times a day) and never a substitute for it.",
    )
    duration_text: Optional[str] = Field(
        default=None,
        description="e.g. '5 days', '2 weeks' -- only from an explicit unit (days/weeks/months) in the text. A bare number with no unit (e.g. a quantity in parentheses) is NOT a duration.",
    )
    duration_days: Optional[int] = Field(default=None, description="duration_text converted to a day count, only when unambiguous.")
    instructions: Optional[str] = Field(default=None, description="Any other explicit instruction specific to this medicine.")
    common_use: Optional[str] = Field(
        default=None,
        description="A short, general, well-known reason this TYPE of medicine is commonly used (e.g. 'commonly used to reduce fever') -- only for genuinely well-established, widely-known medicines; null otherwise. Never a clinical judgement about this specific patient's case.",
    )
    confidence: float = Field(description="Your own confidence, 0.0-1.0, that you read THIS MEDICINE'S NAME correctly from the image -- not how common or plausible the name is.")


class _OpenRouterMetadata(BaseModel):
    prescriber_name: Optional[str] = Field(
        default=None,
        description="The prescribing doctor's name only, WITHOUT a leading 'Dr.'/'Dr'/'Doctor' title or trailing qualifications like 'M.D.' -- e.g. 'A. Sharma', not 'Dr. A. Sharma, M.D.'.",
    )
    prescriber_registration: Optional[str] = None
    clinic_name: Optional[str] = None
    patient_name: Optional[str] = None
    indication_notes: Optional[str] = None
    notes: Optional[str] = None


class OpenRouterExtraction(BaseModel):
    prescribed_date: Optional[str] = Field(default=None, description="ISO 8601 date (YYYY-MM-DD) if a prescription date is visible, else null.")
    metadata: _OpenRouterMetadata = Field(default_factory=_OpenRouterMetadata)
    medications: List[_OpenRouterMedication] = Field(default_factory=list)
    full_text: str = Field(description="A plain-text transcription of everything legible on the page(s) -- for audit/debug purposes, not further parsed.")


_PROMPT = """You are reading a photograph or scan of a medical prescription, most likely from an Indian clinic or hospital. Extract exactly what is printed or written -- never invent, guess, or infer information that is not actually present on the page.

General rules:
- If a field is not clearly legible or not present, leave it null. Do not guess a plausible-looking value, and do not substitute a different, more "recognizable" medicine name for what is actually printed.
- "duration_text" must come from an explicit unit (days/weeks/months) in the text. Do not treat a bare number (e.g. a quantity written in parentheses with no unit) as a duration.
- List every distinct medicine on the page as a separate entry, even across multiple pages or a multi-page document, even if handwriting or print quality makes you uncertain -- report your actual confidence honestly instead of omitting an uncertain entry or inflating its confidence.
- confidence must reflect how sure YOU are that you read the name correctly, not how common or plausible the medicine name is as a real drug.
- Also provide a plain-text transcription of everything legible on the page(s) in `full_text`.
- Respond with ONLY a single JSON object matching the schema you were given -- no surrounding prose, no markdown code fences.

Indian prescription conventions -- these are required, not optional, and are the most common source of misreading. Apply them carefully:

1. Dash/slash-separated dose patterns (e.g. "1-0-1", "1-1-1", "0-0-1", "1/2-0-1") mean
   Morning-Afternoon-Night (occasionally a 4th position for a bedtime dose), where EACH
   NUMBER is the dose taken AT THAT SPECIFIC TIME -- it is a per-slot indicator, not a
   count of doses to add up, and "0" is an explicit "skip this time", not a dose.
   Count ONLY the nonzero positions when describing frequency, and name which times
   those are:
     "1-0-1"     -> one dose morning, none afternoon, one at night
                    = TWICE daily (Morning, Night) -- NOT three times daily.
     "1-1-1"     -> one dose at each of morning/afternoon/night
                    = THREE TIMES daily (Morning, Afternoon, Night).
     "0-0-1"     -> one dose at night only = ONCE daily (Night).
     "1/2-0-1"   -> half a dose in the morning, none in the afternoon, one at night
                    = TWICE daily (Morning, Night), with a half-dose in the morning --
                    mention the half-dose in `dosage` or `instructions`, not just `frequency`.
   A prescription stating separate lines like "1 Morning, 1 Night" (without dashes)
   follows the exact same logic: two stated times = twice daily, report as
   "Twice Daily (Morning, Night)".

2. Common frequency abbreviations: OD = once daily, BD or BID = twice daily,
   TDS or TID = thrice daily, QID = four times daily, HS = at bedtime/night,
   SOS or PRN = when required/as needed, STAT = immediately (one-time), AC = before
   meals, PC = after meals.

3. "AC", "PC", "before food", "after food", "empty stomach", and similar phrases
   describe TIMING RELATIVE TO A MEAL, not how many times a day the medicine is
   taken. Put these in `timing`. Never let a timing note stand in for `frequency` --
   if the text also states or implies an actual frequency (a dose pattern, an OD/BD/
   TDS-style abbreviation, or explicit times of day), report that real frequency in
   `frequency` even when a timing note is also present elsewhere in the same line.

4. "Tab.", "Cap.", "Syp.", "Inj.", "Susp." prefixes immediately before a medicine
   name indicate its dosage FORM (Tablet/Capsule/Syrup/Injection/Suspension) -- read
   them into `form`, not as part of the medicine's name.

5. A "Tot:" or "Total:" note (e.g. "Tot: 8 Tab", "Total: 16 Tab") states the TOTAL
   QUANTITY to dispense for the entire course (roughly frequency x duration), NOT a
   per-administration amount. Never report this number as `dosage` -- leave `dosage`
   null unless a genuine per-dose amount ("1 tablet", "2 tsp") is stated separately
   from any such total.

6. A composition/ingredient line beneath a brand name (e.g. "DOXYLAMINE 10MG +
   PYRIDOXINE 10MG + FOLIC ACID 2.5MG" printed under "TAB. VOMILAST") describes what
   that ONE branded medicine contains -- it is not a list of separate medicines to
   report individually; keep it associated with the brand name above it (e.g. as
   `generic_name` or `instructions` on that one entry), unless the brand name itself
   is illegible, in which case report what you can read honestly rather than
   inventing a brand name to attach it to.
"""

_RESPONSE_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "prescription_extraction",
        "strict": False,
        "schema": OpenRouterExtraction.model_json_schema(),
    },
}


def _require_api_key() -> str:
    key = settings.OPENROUTER_API_KEY
    if not key:
        raise EnvironmentError(
            "OPENROUTER_API_KEY is not set. Add it to the project root .env as: OPENROUTER_API_KEY=your_key_here"
        )
    return key


def _downscale(img: Image.Image, max_dimension: int = _OPENROUTER_MAX_IMAGE_DIMENSION) -> Image.Image:
    """Shrinks (never enlarges) an image so its longer edge is at most
    `max_dimension`, preserving aspect ratio. A real, measured latency
    contributor: an unscaled multi-megapixel phone photo adds upload time
    and provider-side processing time with no legibility benefit beyond
    this resolution."""
    width, height = img.size
    longest = max(width, height)
    if longest <= max_dimension:
        return img
    scale = max_dimension / longest
    return img.resize((round(width * scale), round(height * scale)), Image.Resampling.LANCZOS)


def _pil_images_to_data_urls(images: List[Image.Image]) -> List[str]:
    urls = []
    for img in images:
        rgb = img.convert("RGB") if img.mode != "RGB" else img
        rgb = _downscale(rgb)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=90)
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        urls.append(f"data:image/jpeg;base64,{b64}")
    return urls


def _build_messages(images: List[Image.Image]) -> list:
    content = [{"type": "text", "text": _PROMPT}]
    for url in _pil_images_to_data_urls(images):
        content.append({"type": "image_url", "image_url": {"url": url}})
    return [{"role": "user", "content": content}]


def _call_openrouter_with_retry(images: List[Image.Image]) -> OpenRouterExtraction:
    """
    Calls OpenRouter with a single, generously-timed attempt (see
    _MAX_OPENROUTER_ATTEMPTS above for why this isn't a multi-attempt retry
    loop) and a bounded per-request timeout. Raises OpenRouterProviderError
    on any failure -- network blip, provider error, timeout, or a response
    that failed to parse as the requested structured schema -- never
    surfaced to an external caller (see prescriptions.py), which only gets
    a generic "temporarily unavailable" message. Kept as a loop (of length
    1) rather than a single try/except so re-introducing bounded retries
    later, if ever warranted, is a one-line change to _MAX_OPENROUTER_ATTEMPTS
    and _OPENROUTER_RETRY_BACKOFF_SECONDS rather than a restructure.
    """
    api_key = _require_api_key()  # permanent config error -- raises immediately, never retried
    messages = _build_messages(images)

    last_exc: Optional[Exception] = None
    for attempt in range(_MAX_OPENROUTER_ATTEMPTS):
        try:
            client = OpenAI(
                api_key=api_key,
                base_url=_OPENROUTER_BASE_URL,
                timeout=_OPENROUTER_REQUEST_TIMEOUT_SECONDS,
            )
            response = client.chat.completions.create(
                model=settings.OPENROUTER_MODEL,
                messages=messages,
                max_tokens=_OPENROUTER_MAX_OUTPUT_TOKENS,
                response_format=_RESPONSE_SCHEMA,
            )
            content = response.choices[0].message.content
            if not content:
                raise ValueError("OpenRouter response did not include any content")
            return OpenRouterExtraction.model_validate(json.loads(content))
        except (json.JSONDecodeError, ValidationError) as exc:
            last_exc = ValueError(f"OpenRouter response did not include valid structured output: {exc}")
        except Exception as exc:  # noqa: BLE001 -- deliberately broad: network/auth/parse errors all count
            last_exc = exc
        if attempt < _MAX_OPENROUTER_ATTEMPTS - 1:
            logger.warning(
                "[openrouter] extraction call failed (attempt %d/%d), retrying: %s",
                attempt + 1, _MAX_OPENROUTER_ATTEMPTS, last_exc,
            )
            time.sleep(_OPENROUTER_RETRY_BACKOFF_SECONDS[attempt])

    raise OpenRouterProviderError(
        f"OpenRouter extraction unavailable after {_MAX_OPENROUTER_ATTEMPTS} attempts: {last_exc}"
    ) from last_exc


def extract_prescription(images: List[Image.Image]) -> OpenRouterExtraction:
    """
    images: PIL.Image pages already decoded from the uploaded file/PDF (see
    app/utils.py). All pages are sent in one request so the model can
    reason about a multi-page prescription holistically, rather than
    page-by-page.
    """
    return _call_openrouter_with_retry(images)


# ---------------------------------------------------------------------------
# Mapping into this service's existing, unchanged response contracts.
# ---------------------------------------------------------------------------

_DURATION_DAYS_RE = re.compile(r"(\d+)\s*day", re.IGNORECASE)


def _derive_duration_days(duration_text: Optional[str], llm_value: Optional[int]) -> Optional[int]:
    """Prefers a deterministic regex derivation from duration_text (same
    logic the previous adapter used) over trusting the model's own
    arithmetic, when duration_text explicitly says "N day(s)" -- falls back
    to the model's value for week/month-stated durations this regex doesn't
    cover."""
    if duration_text:
        m = _DURATION_DAYS_RE.search(duration_text)
        if m:
            return int(m.group(1))
    return llm_value


def to_extraction_out(result: OpenRouterExtraction) -> PrescriptionExtractionOut:
    """Maps to Enervara's /extract contract -- unchanged field names/shape."""
    medications = [
        MedicationOut(
            name=med.name,
            generic_name=med.generic_name,
            strength=med.strength,
            form=med.form.upper() if med.form else None,
            route=med.route.upper() if med.route else None,
            dosage=med.dosage,
            frequency=med.frequency,
            timing=med.timing,
            duration_text=med.duration_text,
            duration_days=_derive_duration_days(med.duration_text, med.duration_days),
            instructions=med.instructions,
            common_use=med.common_use,
            confidence=med.confidence,
        )
        for med in result.medications
    ]
    return PrescriptionExtractionOut(
        prescribed_date=result.prescribed_date,
        metadata=PrescriptionMetadataOut(
            prescriber_name=result.metadata.prescriber_name,
            prescriber_registration=result.metadata.prescriber_registration,
            clinic_name=result.metadata.clinic_name,
            patient_name=result.metadata.patient_name,
            indication_notes=result.metadata.indication_notes,
            notes=result.metadata.notes,
        ),
        medications=medications,
        suggested_speciality_slug=None,
        suggested_speciality_reason=None,
    )


def to_process_medicines(result: OpenRouterExtraction) -> List[dict]:
    """
    Maps to this service's own /process response shape (schemas/prescription.py
    Medicine model) -- back-compat field names unchanged, but there is no
    catalog match behind any of these anymore: id/source/match_type/
    brand_name/manufacturer reflect that honestly rather than implying a
    catalog cross-reference that no longer happens.
    """
    return [
        {
            "name": med.name,
            "confidence": round(med.confidence * 100.0, 1),
            "dosage": med.dosage or "N/A",
            "frequency": med.frequency or "N/A",
            "duration": med.duration_text or "N/A",
            "raw_line": None,
            "id": None,
            "generic_name": med.generic_name,
            "brand_name": None,
            "strength": med.strength,
            "dosage_form": med.form.lower() if med.form else None,
            "route": med.route.lower() if med.route else None,
            "manufacturer": None,
            "match_type": "LLM_EXTRACTED",
            "source": "openrouter",
        }
        for med in result.medications
    ]


_DR_PREFIX_RE = re.compile(r"^\s*dr\.?\s+", re.IGNORECASE)


def to_patient_info_text(result: OpenRouterExtraction) -> str:
    meta = result.metadata
    # Prompted to return the name without a "Dr." prefix (see
    # _OpenRouterMetadata.prescriber_name) -- stripped defensively here too,
    # so a prefix the model includes anyway never doubles up with the one
    # added below.
    prescriber_name = _DR_PREFIX_RE.sub("", meta.prescriber_name).strip() if meta.prescriber_name else None
    lines = [
        v
        for v in (
            f"Dr. {prescriber_name}" if prescriber_name else None,
            f"Reg No: {meta.prescriber_registration}" if meta.prescriber_registration else None,
            meta.clinic_name,
            f"Patient: {meta.patient_name}" if meta.patient_name else None,
            meta.indication_notes,
            meta.notes,
        )
        if v
    ]
    return "\n".join(lines) if lines else "Patient details not detected clearly."
