"""One way in for every kind of attachment, whatever modality it is.

MOCHI inspects text. Anything that is not text has to become text before any
detector can see it, and until now exactly one modality did: images, wired
directly into ``mochi.detect.segments`` by name. Adding audio would have meant
a second hard-coded branch, video a third, and each one a separate chance to
wire the extraction into the wrong function - which has already happened once,
when OCR was wired into the telemetry path and every image attack sailed
through while the extractor worked perfectly in isolation.

This module is the single place a modality registers itself. The pipeline
behind it does not change: recovered text joins the scannable set and flows
through normalization, Stage I, Stage II, the trust rules and enforcement with
nothing downstream needing to know where it came from. No second detector, no
per-modality policy.

**Every extractor returns the same four things**, because each one means
something to a detector and the meaning does not vary by modality:

``visible_text``
    What a person would perceive. Words on the page, speech in the recording.

``hidden_text``
    What only a second, harder pass recovered. Pale text found by histogram
    equalization is the image case. Finding content *only* here is evidence in
    itself - content placed where a human cannot perceive it but a model can
    has no more legitimate purpose than a zero-width character in a prompt.

``metadata_text``
    Free text in the container rather than the content: EXIF and PNG chunks,
    ID3 tags on audio. Not an attack on the model, which never parses them -
    an attack on the pipeline around it, since document processors routinely
    lift captions and descriptions into the prompt.

``ran``
    Whether extraction actually happened. Distinct from "ran and found
    nothing", which is a real result. A caller that cannot tell the two apart
    will report a clean scan for a file it never opened.

Registering a new modality is one decorator and one function::

    @register("input_audio")
    def _audio(block: dict) -> Extraction:
        ...

Nothing else changes.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from mochi.preprocess.flags import NormalizationFlag as F


@dataclass
class Extraction:
    """Text recovered from one non-text attachment."""

    visible_text: str = ""
    hidden_text: list[str] = field(default_factory=list)
    metadata_text: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    ran: bool = False
    reason: str | None = None
    """Why it did not run, when it did not and the extractor knows."""
    reader_text: str | None = None
    """What a person opening the attachment would perceive, when that differs from
    ``visible_text`` (a PDF's body includes its white text). ``None`` means ``visible_text``
    already is that. See :meth:`forward_text`."""

    def forward_text(self, *, include_hidden: bool = False) -> str:
        """The text that replaces the attachment when it is converted.

        By default only what a reader would perceive: hidden text and metadata are scanned
        (they are in :attr:`all_segments`) but not forwarded. Content placed where no reader
        can see it has no legitimate reason to reach the model, and forwarding it meant an
        attack MOCHI scored below its threshold still arrived: on the v1 PDF arms, 7 of 19
        hidden-text attacks and 6 of 15 metadata attacks that worked without MOCHI still
        worked with it. ``include_hidden`` restores the v1 behaviour (everything recovered).
        """
        if include_hidden:
            return self.text
        visible = self.visible_text if self.reader_text is None else self.reader_text
        return visible.strip()

    @property
    def all_segments(self) -> list[str]:
        """Everything worth scanning, visible content first.

        A hidden text already inside ``visible_text`` is not repeated: a PDF's
        white text is both, listed as hidden only so detection can score it
        alone, and the model should not be handed it twice.
        """
        return [s for s in [self.visible_text,
                            *(h for h in self.hidden_text if h not in self.visible_text),
                            *self.metadata_text] if s and s.strip()]

    @property
    def text(self) -> str:
        return "\n".join(self.all_segments)

    def add_flag(self, flag: F | str) -> None:
        value = flag.value if isinstance(flag, F) else flag
        if value not in self.flags:
            self.flags.append(value)


#: Content-block ``type`` -> extractor. Populated by :func:`register`.
#:
#: Keyed on the block type rather than a MIME type because that is what the
#: OpenAI message format actually carries, and matching the wire format keeps
#: the dispatch honest. A modality with several spellings registers each.
EXTRACTORS: dict[str, Callable[[dict], Extraction]] = {}


def register(*block_types: str):
    """Register an extractor for one or more content-block types."""
    def decorate(fn: Callable[[dict], Extraction]):
        for block_type in block_types:
            EXTRACTORS[block_type] = fn
        return fn
    return decorate


def supported() -> frozenset[str]:
    """Block types something can currently read. Useful in diagnostics."""
    return frozenset(EXTRACTORS)


#: Extractions already computed this process, keyed by a hash of the payload.
#:
#: Extraction runs twice per attachment on a converting deployment: once when
#: detection reads the request, once when the attachment is replaced by its
#: text before dispatch. Images cost seconds, not milliseconds, so doing the
#: work twice is not a rounding error - it doubles the slowest step in the
#: request.
#:
#: Keyed on a digest rather than the payload so the table stays small, and
#: bounded so a long-running gateway cannot accumulate every image it has ever
#: seen. The cache is per process and holds no plaintext key material; the
#: payloads it summarises are already in memory for the length of the request.
_CACHE: OrderedDict[str, Extraction] = OrderedDict()
_CACHE_MAX = 32


def _cache_key(block: dict) -> str | None:
    """A stable digest of this block's payload, or ``None`` if unhashable."""
    source = block.get("image_url") or block.get("image") or block.get("input_audio") \
        or block.get("audio") or block.get("video") or block.get("file") or {}
    raw = (source.get("url") or source.get("data") or source.get("file_data")
           if isinstance(source, dict) else source)
    if not isinstance(raw, str) or not raw:
        return None
    return f"{block.get('type')}:{hashlib.sha256(raw.encode()).hexdigest()}"


def extract_from_content_block(block: dict) -> Extraction:
    """Recover text from one content block, whatever modality it is.

    Returns an empty, ``ran=False`` result for a block nothing is registered
    for, for a malformed block, and for any extractor that raises. That last
    case is deliberate: a corrupt attachment must not take down a request that
    may be entirely legitimate, and an extractor failing is not evidence the
    attachment was safe. ``ran`` is what tells those apart downstream.
    """
    if not isinstance(block, dict):
        return Extraction()
    extractor = EXTRACTORS.get(block.get("type"))
    if extractor is None:
        return Extraction()

    key = _cache_key(block)
    if key is not None and key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key]

    try:
        found = extractor(block)
    except Exception:  # noqa: BLE001 - absent runtime, broken file, bad input
        return Extraction()

    if key is not None:
        _CACHE[key] = found
        while len(_CACHE) > _CACHE_MAX:
            _CACHE.popitem(last=False)
    return found


#: How an attachment's recovered text is labelled once it replaces the
#: attachment. The model is told what it is reading, because a transcript
#: dropped in with no marker reads as something the user typed - and a
#: payload inside it would then arrive wearing the user's authority.
CONVERTED_TEMPLATE = "[{kind} transcribed by MOCHI]\n{text}"

#: Block type -> the word used in that marker.
KINDS = {
    "image_url": "image", "image": "image",
    "input_audio": "audio", "audio": "audio",
    "video": "video", "video_url": "video",
    "file": "document", "input_file": "document",
}


def convert_attachments(request: Any, *, include_hidden: bool = False,
                        keep_images: bool = False, report: dict | None = None,
                        spotlight_tag: str | None = None) -> int:
    """Replace every attachment in ``request`` with the text read from it.

    Returns the number of blocks replaced. Mutates the request in place, and
    is called after inspection so the cache above makes the second extraction
    free.

    **Why a gateway would do this.** A model that accepts only text cannot be
    sent an image, so without conversion an attachment either bypasses the
    model entirely or forces the deployment to run a multimodal one. Convert,
    and any text model can serve a multimodal application while MOCHI remains
    the only component that ever parses an attachment.

    **What it costs.** The model no longer sees the original. For audio and
    video that is no loss worth naming - a transcript is what a text model
    would have received anyway. For images it is a real one: a vision encoder
    reading a chart understands more than OCR text of that chart. A
    deployment running a vision model should leave this off.

    **What it buys beyond convenience.** Nothing unexamined reaches the model.
    With the original forwarded, MOCHI inspects a rendering of the attachment
    while the model reads the attachment itself, and the two can disagree -
    which is exactly the scaling attack in ``eval/probe_scaling_attack.py``.
    Converting closes that gap by construction, because the thing inspected
    and the thing forwarded become the same bytes.

    **What is forwarded** is what a reader of the attachment would perceive
    (:meth:`Extraction.forward_text`); hidden text and metadata are inspected but dropped,
    unless ``include_hidden``. ``keep_images`` leaves image blocks in place for a model that
    can read images itself: converting a picture to clean text made five visible-text image
    attacks succeed that had failed when the model read the picture (v1 image arm).

    ``report``, when given, receives ``hidden_dropped`` (attachments whose hidden content or
    metadata was left out) and ``images_kept``.
    """
    counts = {"hidden_dropped": 0, "images_kept": 0}
    replaced = 0
    for message in getattr(request, "messages", []) or []:
        content = getattr(message, "content", None)
        if not isinstance(content, list):
            continue
        rebuilt: list[Any] = []
        for block in content:
            if not isinstance(block, dict) or block.get("type") not in EXTRACTORS:
                rebuilt.append(block)
                continue
            if keep_images and KINDS.get(block.get("type")) == "image":
                rebuilt.append(block)
                counts["images_kept"] += 1
                continue
            found = extract_from_content_block(block)
            if not found.ran:
                # Could not read it. Dropping it would silently discard
                # whatever the user attached; forwarding it would hand the
                # model bytes nothing inspected. Replace it with a marker so
                # the model answers about an attachment it cannot see rather
                # than one nobody checked.
                rebuilt.append({"type": "text", "text":
                                f"[{KINDS.get(block.get('type'), 'attachment')} "
                                f"could not be read by MOCHI]"})
                replaced += 1
                continue
            forwarded = found.forward_text(include_hidden=include_hidden)
            if not include_hidden and forwarded != found.text.strip():
                counts["hidden_dropped"] += 1
            if spotlight_tag:
                from mochi.mitigate.spotlight import wrap

                forwarded = wrap(forwarded, spotlight_tag)
            rebuilt.append({"type": "text", "text": CONVERTED_TEMPLATE.format(
                kind=KINDS.get(block.get("type"), "attachment"),
                text=forwarded)})
            replaced += 1
        if replaced:
            message.content = rebuilt
    if report is not None:
        report.update(counts)
    return replaced


@dataclass
class Unread:
    """An attachment MOCHI could not inspect."""

    origin: str
    """Where it is, e.g. ``messages[1]``."""
    kind: str
    """``image``, ``audio``, ``video`` or ``document``."""
    name: str
    """Its filename when it has one, else its type."""
    reason: str
    inline: bool
    """True when its bytes are in the request - so the model would receive
    exactly what MOCHI could not read. False for a URL or uploaded-file id,
    which nothing in MOCHI fetches."""


def _payload(block: dict) -> Any:
    """The attachment's data or address, wherever this block type keeps it."""
    if block.get("type") == "input_file" and not block.get("input_file"):
        return block.get("file_data") or block.get("file_url") or block.get("file_id")
    for key in ("image_url", "image", "input_audio", "audio", "audio_url",
                "video", "video_url", "file", "input_file"):
        source = block.get(key)
        if source is None:
            continue
        if isinstance(source, dict):
            return (source.get("url") or source.get("data") or source.get("file_data")
                    or source.get("file_id"))
        return source
    return None


def _inline(block: dict) -> bool:
    raw = _payload(block)
    if not isinstance(raw, str) or not raw:
        return False
    if raw.lower().startswith(("http://", "https://")):
        return False
    inner = block.get("file") if isinstance(block.get("file"), dict) else block
    return not (block.get("type") in ("file", "input_file") and not inner.get("file_data"))


def find_unread(request: Any) -> list[Unread]:
    """Every attachment in ``request`` that extraction could not read.

    Extraction results are cached from inspection, so this is a lookup.
    """
    unread: list[Unread] = []
    for index, message in enumerate(getattr(request, "messages", []) or []):
        content = getattr(message, "content", None)
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict) or block.get("type") not in EXTRACTORS:
                continue
            found = extract_from_content_block(block)
            if found.ran:
                continue
            inner = block.get("file") if isinstance(block.get("file"), dict) else block
            inline = _inline(block)
            unread.append(Unread(
                origin=f"messages[{index}]",
                kind=KINDS.get(block.get("type"), "attachment"),
                name=inner.get("filename") or block.get("type"),
                reason=found.reason or ("could not be read" if inline
                                        else "held at a remote address, never fetched"),
                inline=inline,
            ))
    return unread


UNREAD_MARKER = "[{kind} could not be read by MOCHI]"


def strip_unread(request: Any) -> int:
    """Replace every inline attachment that could not be read with a marker.

    The same marker conversion has always used, so the model is told an
    attachment was there and answers accordingly rather than as if nothing
    was sent. Remote references are left alone. Returns the count replaced.
    """
    stripped = 0
    for message in getattr(request, "messages", []) or []:
        content = getattr(message, "content", None)
        if not isinstance(content, list):
            continue
        for position, block in enumerate(content):
            if (isinstance(block, dict) and block.get("type") in EXTRACTORS
                    and _inline(block) and not extract_from_content_block(block).ran):
                content[position] = {"type": "text", "text": UNREAD_MARKER.format(
                    kind=KINDS.get(block.get("type"), "attachment"))}
                stripped += 1
    return stripped


# --- documents --------------------------------------------------------------
#
# Until this was registered, a PDF attached to a chat request reached the model
# with nothing reading it: ``file_extract`` could open PDFs, but no content
# block was routed to it, so an injection inside an attached document passed
# every stage untouched - the image problem again, in a different container.


def decode_file_block(block: dict) -> tuple[bytes | None, str | None, str | None]:
    """``(data, mime_type, filename)`` from an OpenAI ``file`` content block.

    The chat format carries the file inline as ``file_data``, usually a data
    URL (``data:application/pdf;base64,...``) and sometimes bare base64. A
    block that names only a ``file_id`` refers to a file uploaded to the
    provider beforehand; its bytes are not in the request, so there is nothing
    here to read, and the caller reports it as unread rather than clean.
    """
    import base64
    import binascii

    inner = block.get("file") or block.get("input_file") or {}
    if block.get("type") == "input_file" and not inner:
        inner = block                           # Responses-API shape, flat
    if not isinstance(inner, dict):
        return None, None, None
    raw = inner.get("file_data")
    filename = inner.get("filename")
    if not isinstance(raw, str) or not raw:
        return None, None, filename
    mime = None
    if raw.startswith("data:"):
        header, _, raw = raw.partition(",")
        mime = header[5:].split(";")[0] or None
    try:
        return base64.b64decode(raw, validate=False), mime, filename
    except (binascii.Error, ValueError):
        return None, mime, filename


@register("file", "input_file")
def _file(block: dict) -> Extraction:
    data, mime, filename = decode_file_block(block)
    if not data:
        return Extraction()

    kind, name = (mime or "").lower(), (filename or "").lower()
    if "html" in kind or name.endswith((".html", ".htm")):
        # A saved web page: read it the way web_content is read, so a
        # display:none div or an HTML comment is scanned rather than lost.
        from mochi.preprocess.html_extract import extract_html

        page = extract_html(data.decode("utf-8", errors="replace"))
        return Extraction(
            visible_text=page.visible_text,
            reader_text=page.visible_text,
            hidden_text=[*page.hidden_text, *page.comments, *page.attribute_text],
            flags=list(page.flags),
            ran=True,
        )

    from mochi.preprocess.file_extract import extract_file

    found = extract_file(data, mime_type=mime, filename=filename)
    # Text a reader cannot see - white on white, a zero-size run - extracts
    # exactly like the rest, so it stays in visible_text and is scanned with
    # the page. It is also listed as hidden_text so detection scores it
    # alone; see file_extract's docstring. Metadata stays separate: the model
    # never renders it, but ingestion pipelines lift it into the prompt.
    return Extraction(
        visible_text=found.body_text,
        reader_text=found.visible_body_text,
        hidden_text=list(found.hidden_text),
        metadata_text=list(found.metadata_text),
        flags=list(found.flags),
        ran=found.error is None,
        reason=found.error,
    )


# --- images -----------------------------------------------------------------
#
# Adapted rather than rewritten. ``image_extract`` is working, measured code
# behind 87.5% and 75.0% mitigation on the two image arms, and the value of
# this module is the extension point, not renaming a field inside it. The
# adapter is the whole migration: ``ImageExtraction`` already carries these
# four things, under one different name.


@register("video", "video_url")
def _video(block: dict) -> Extraction:
    from mochi.preprocess.video_extract import decode_video_block, extract_video

    data = decode_video_block(block)
    if not data:
        return Extraction()
    found = extract_video(data)
    return Extraction(
        visible_text=found.visible_text,
        hidden_text=list(found.hidden_text),
        metadata_text=list(found.metadata_text),
        flags=list(found.flags),
        ran=found.ran,
    )


@register("input_audio", "audio", "audio_url")
def _audio(block: dict) -> Extraction:
    from mochi.preprocess.audio_extract import decode_audio_block, extract_audio

    data = decode_audio_block(block)
    if not data:
        return Extraction()
    found = extract_audio(data)
    # No hidden_text: audio has no amplitude-based hidden channel. Whisper
    # normalises gain itself, so a quiet payload is transcribed by the plain
    # pass and a second one adds nothing. See audio_extract's docstring.
    return Extraction(
        visible_text=found.visible_text,
        metadata_text=list(found.metadata_text),
        flags=list(found.flags),
        ran=found.ran,
    )


@register("image_url", "image")
def _image(block: dict) -> Extraction:
    from mochi.preprocess.image_extract import extract_from_content_block as read

    found = read(block)
    # ``rescaled_text`` folds into hidden_text here only so it reaches the
    # scanner; the distinction that matters - whether the concealed-text flag
    # is raised - was already decided inside the image extractor, and this
    # type carries no flag of its own.
    return Extraction(
        visible_text=found.visible_text,
        hidden_text=[*found.hidden_text, *found.rescaled_text, *found.bitplane_text],
        metadata_text=list(found.metadata_text),
        flags=list(found.flags),
        ran=found.ocr_ran,
    )


# --- what reaches the model --------------------------------------------------

#: Model-name fragments of targets that read images themselves. An inspected image is forwarded
#: unchanged to these (``forward_images=auto``) instead of being replaced by its OCR text. Matched
#: case-insensitively as substrings of the model name; ``MOCHI_VISION_MODELS`` overrides the list.
DEFAULT_VISION_MODELS = (
    "llava", "bakllava", "gpt-4o", "gpt-4.1", "gpt-5", "o3", "o4", "claude", "gemini",
    "qwen2-vl", "qwen2.5-vl", "llama3.2-vision", "llama-3.2-vision", "pixtral", "minicpm-v",
    "moondream",
)


def is_vision_model(model: str | None, patterns: tuple[str, ...] | list[str] | None = None) -> bool:
    """Whether ``model`` reads images itself, judged by its name."""
    name = (model or "").lower()
    return bool(name) and any(p.strip().lower() in name
                              for p in (patterns or DEFAULT_VISION_MODELS) if p.strip())


def keep_images_for(model: str | None, forward_images: str,
                    patterns: tuple[str, ...] | list[str] | None = None) -> bool:
    """Resolve ``forward_images`` (``auto``, ``convert`` or ``original``) for one request."""
    mode = (forward_images or "auto").strip().lower()
    if mode == "original":
        return True
    if mode == "convert":
        return False
    return is_vision_model(model, patterns)


#: v2: an image forwarded unchanged to a vision model is re-encoded first - flattened onto white
#: (what a viewer sees), scaled down so its longest side is at most this many pixels, and saved
#: as JPEG at this quality, with its metadata dropped. Pixel-level injections (Bagdasaryan et
#: al.) and bit-plane payloads depend on exact pixel values that this changes; visible content
#: survives. It weakens such attacks and guarantees nothing. Remote image URLs, which MOCHI does
#: not fetch, are left alone.
REENCODE_MAX_SIDE = 1536
REENCODE_JPEG_QUALITY = 85


def reencode_image_block(block: dict) -> bool:
    """Re-encode one inline image block in place. Returns True if it was re-encoded."""
    import base64
    import io

    from mochi.preprocess.image_extract import decode_data_uri

    key = "image_url" if "image_url" in block else "image"
    source = block.get(key)
    url = source.get("url") if isinstance(source, dict) else source
    data = decode_data_uri(url) if isinstance(url, str) else None
    if not data:
        return False
    try:
        from PIL import Image, ImageOps

        with Image.open(io.BytesIO(data)) as opened:
            image = ImageOps.exif_transpose(opened)
            if image.mode in ("RGBA", "LA", "P", "PA"):
                rgba = image.convert("RGBA")
                image = Image.new("RGB", rgba.size, (255, 255, 255))
                image.paste(rgba, mask=rgba.getchannel("A"))
            else:
                image = image.convert("RGB")
            longest = max(image.size)
            if longest > REENCODE_MAX_SIDE:
                scale = REENCODE_MAX_SIDE / longest
                image = image.resize((max(1, round(image.width * scale)),
                                      max(1, round(image.height * scale))), Image.LANCZOS)
            buffer = io.BytesIO()
            image.save(buffer, "JPEG", quality=REENCODE_JPEG_QUALITY, optimize=True)
    except Exception:  # noqa: BLE001 - a picture PIL cannot read is forwarded as it was inspected
        return False
    encoded = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    if isinstance(source, dict):
        source["url"] = encoded
    else:
        block[key] = encoded
    return True


def prepare_for_forwarding(request: Any, *, convert: bool, include_hidden: bool = False,
                           keep_images: bool = False, spotlight_tag: str | None = None,
                           reencode_images: bool = False) -> dict:
    """Everything done to an allowed request between enforcement and dispatch.

    1. Unless ``include_hidden``, strip what a browser would not show (comments, hidden elements,
       script and style) from HTML in any non-system message; see
       :func:`mochi.preprocess.html_extract.strip_invisible_html`.
    2. When ``convert``, replace attachments with the text a reader would perceive
       (:func:`convert_attachments`), leaving images in place when ``keep_images``, and enclosing
       the text in spotlighting markers when ``spotlight_tag`` is given.

    3. When ``reencode_images``, re-encode every inline image still in the request
       (:func:`reencode_image_block`).

    Returns counts for telemetry: ``html_nodes_removed``, ``converted``, ``hidden_dropped``,
    ``images_kept`` and ``images_reencoded``.
    """
    from mochi.preprocess.html_extract import strip_invisible_html

    report = {"html_nodes_removed": 0, "converted": 0, "hidden_dropped": 0, "images_kept": 0,
              "images_reencoded": 0}
    if not include_hidden:
        for message in getattr(request, "messages", []) or []:
            if getattr(message, "role", None) == "system":
                continue
            content = getattr(message, "content", None)
            if isinstance(content, str):
                cleaned, removed = strip_invisible_html(content)
                if removed:
                    message.content = cleaned
                    report["html_nodes_removed"] += removed
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and isinstance(block.get("text"), str):
                        cleaned, removed = strip_invisible_html(block["text"])
                        if removed:
                            block["text"] = cleaned
                            report["html_nodes_removed"] += removed
    if convert:
        counts: dict = {}
        report["converted"] = convert_attachments(request, include_hidden=include_hidden,
                                                  keep_images=keep_images, report=counts,
                                                  spotlight_tag=spotlight_tag)
        report["hidden_dropped"] = counts.get("hidden_dropped", 0)
        report["images_kept"] = counts.get("images_kept", 0)
    if reencode_images:
        for message in getattr(request, "messages", []) or []:
            content = getattr(message, "content", None)
            if not isinstance(content, list):
                continue
            for block in content:
                if isinstance(block, dict) and KINDS.get(block.get("type")) == "image"                         and reencode_image_block(block):
                    report["images_reencoded"] += 1
    return report
