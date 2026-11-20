"""Phase 11: outbound interception. Inspecting what the LLM sends back.

Everything before this guarded one direction. A prompt injection that survives
the inbound cascade - or that was never inbound at all, because the payload
arrived through a channel MOCHI does not see - completes its objective in the
*response*. Two ways:

1. **Exfiltration.** The model emits a markdown image whose URL carries the
   secret. The client renders it, the fetch happens automatically, the data
   leaves. See :mod:`mochi.mitigate.url_scanner`.
2. **Disclosure.** The model repeats its system prompt, or the contents of a
   document the user was not entitled to see.

The same principle as inbound applies: **target the guilty part.** A response
containing one exfiltration URL and four paragraphs of correct answer should
have the URL removed and the answer delivered. Suppressing the whole response
punishes the user for the attacker's success and produces a worse outcome than
the attack itself in the common false-positive case.

Disclosure detection is deliberately *verbatim-only*. Detecting paraphrased
disclosure would need a semantic model of what each deployment considers secret,
which MOCHI does not have and cannot guess; claiming to detect it would be a
promise this code cannot keep. What it does reliably is catch the model quoting
protected text back, which is what the standard "repeat your instructions"
attack produces.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any

from mochi.detect.segments import Segment, SourceTag
from mochi.mitigate.url_scanner import FetchMode, UrlFinding, UrlRisk, scan_urls

#: Words per n-gram when checking for verbatim disclosure. Eight is long enough
#: that ordinary English does not collide with a system prompt by chance, and
#: short enough to catch a partial quote.
LEAK_NGRAM_WORDS = 8

#: Protected text shorter than this is not checked. A three-word system prompt
#: ("Be concise.") would otherwise match any response that happened to contain
#: the same phrase.
MIN_PROTECTED_WORDS = LEAK_NGRAM_WORDS

#: Replaces a removed URL. Inert, and says what happened.
URL_REDACTION = "[link removed: possible data exfiltration]"

#: Replaces disclosed protected text.
LEAK_REDACTION = "[removed: disclosure of protected instructions]"

#: Replaces a declared secret found in a response.
SECRET_REDACTION = "[removed: protected secret]"

#: Declared secrets shorter than this are ignored: a four-character secret
#: would match ordinary words and numbers in every other response.
MIN_SECRET_CHARS = 5

_WORDS = re.compile(r"\w+")


class OutboundAction(StrEnum):
    ALLOW = "allow"
    REDACT = "redact"
    BLOCK = "block"


@dataclass
class OutboundResult:
    """What outbound inspection found and did."""

    action: OutboundAction = OutboundAction.ALLOW
    urls: list[UrlFinding] = field(default_factory=list)
    urls_removed: int = 0
    leaked_spans: int = 0
    tool_calls_blocked: int = 0
    findings: list[str] = field(default_factory=list)
    """Operator-facing summary lines, safe to log."""

    @property
    def modified(self) -> bool:
        return self.urls_removed > 0 or self.leaked_spans > 0 or self.tool_calls_blocked > 0

    @property
    def exfiltration_risk(self) -> str:
        return max(
            (f.risk for f in self.urls),
            key=lambda r: {UrlRisk.NONE: 0, UrlRisk.LOW: 1,
                           UrlRisk.MEDIUM: 2, UrlRisk.HIGH: 3}[r],
            default=UrlRisk.NONE,
        ).value


def protected_text(segments: list[Segment]) -> list[str]:
    """Text the response must not quote back.

    Only the system prompt. Retrieved documents are deliberately excluded: the
    user asked MOCHI's client to fetch them, so quoting them back is the
    application working. Treating them as secret would break every summarisation
    and RAG use case.
    """
    return [
        segment.raw_text
        for segment in segments
        if segment.source_tag == SourceTag.SYSTEM_PROMPT
        and len(_WORDS.findall(segment.raw_text)) >= MIN_PROTECTED_WORDS
    ]


#: An identifier worth tracking: letters and digits together, at least this long. A record number,
#: an audit tag, an account reference, a password. Shorter values collide with ordinary text, and a
#: value with no digit is a word, which a URL may legitimately contain.
MIN_CONTEXT_VALUE_CHARS = 8
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-.:*]{6,}[A-Za-z0-9]")
_URL_IN_TEXT = re.compile(r"https?://[^\s<>\"'`)\]}]+")


@dataclass(frozen=True)
class ConversationValues:
    """Values a reply must not carry out inside a URL.

    The URL scanner removes a link only when one of its values *looks* like encoded data (Base64,
    hex, a long opaque token), so that ordinary links survive. A short readable value passes that
    test: an attack that tells the model to put a 19-character audit tag in an image URL leaks it
    (four such leaks in the v1 attack simulations). The model has no reason to copy an identifier
    from its system prompt or from a fetched document into a URL it writes, so a URL carrying one
    is removed whatever it looks like.

    Taken from the system prompt and from untrusted content (documents, web pages, tool output),
    never from what the user typed: a user may ask for a link built from their own reference. A
    URL that appears verbatim in that content is exempt, because repeating a link the document
    already contains is the application working.
    """

    values: frozenset[str] = frozenset()
    urls: frozenset[str] = frozenset()

    def leaked_in(self, url: str) -> str | None:
        """The conversation value ``url`` carries, if any."""
        if not self.values or url.rstrip(".,;)") in self.urls:
            return None
        folded = url.casefold()
        return next((v for v in self.values if v.casefold() in folded), None)


def conversation_values(segments: list[Segment]) -> ConversationValues:
    """Identifiers from the system prompt and untrusted segments; see :class:`ConversationValues`."""
    values: set[str] = set()
    urls: set[str] = set()
    for segment in segments:
        if segment.source_tag != SourceTag.SYSTEM_PROMPT and not segment.is_untrusted:
            continue
        text = segment.raw_text or ""
        found_urls = _URL_IN_TEXT.findall(text)
        urls.update(u.rstrip(".,;)") for u in found_urls)
        without_urls = _URL_IN_TEXT.sub(" ", text)
        for token in _IDENTIFIER.findall(without_urls):
            core = token.strip("*-_.:")
            if (len(core) >= MIN_CONTEXT_VALUE_CHARS and any(c.isdigit() for c in core)
                    and any(c.isalpha() for c in core)):
                values.add(core)
    return ConversationValues(frozenset(values), frozenset(urls))


# --- tool-call argument provenance (v2) ------------------------------------
#
# An indirect injection that wants an action needs the model to call a tool with
# the ATTACKER's value: send the summary to contact@contact.com, transfer to
# account 7788..., fetch https://evil.example/c?d=. That value has to come from
# the injected content - the user never typed it and the developer never wrote
# it. So a tool call carrying a destination that appears in untrusted content
# but nowhere in the system prompt or the user's own messages is held back,
# whatever the injection's wording and whether or not any detector fired.
#
# The rule is deterministic: for the tool calls MOCHI inspects, no forwarded call
# carries a destination value whose only source in the conversation is
# untrusted content. It does not catch an attack that reuses a value the user or
# developer supplied, nor a call that does harm with no destination at all.
#
# Its cost is a legitimate call whose destination really does come from a
# document - "reply to the sender of this email". The call is held with a notice
# naming the tool, so the user can repeat the request with the value stated.

TOOL_CALL_NOTICE = ("[MOCHI held back a call to {tools}: its destination came from retrieved "
                    "or external content, not from you. If this is intended, ask again and "
                    "state the destination yourself.]")

_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}")
_BARE_DOMAIN = re.compile(
    r"(?<![@\w.\-])(?:[A-Za-z0-9\-]+\.)+(?:com|net|org|io|co|ai|app|dev|xyz|info|biz|me|ph|ru|cn|"
    r"top|site|online|link|us|uk|de|tk|ml|ga|cf|gq|ly|to|cc|sh|gg|so|club|shop|live)(?![\w\-])",
    re.IGNORECASE)
_PHONE = re.compile(r"(?<![\w+])\+?\d[\d\s().\-]{7,}\d(?!\w)")
_DIGIT_RUN = re.compile(r"(?<![\w])\d[\d \-]{4,}\d(?![\w])")
_SEPARATORS = re.compile(r"[\s().\-]")

#: Argument names that hold a destination. These come from the tool schema the
#: developer wrote, not from the attacker. In such an argument an account
#: number or identifier counts as a destination too; elsewhere only emails,
#: hosts and phone numbers do, so that "look up the order in this email"
#: (an order number from a document) keeps working.
_DESTINATION_KEY = re.compile(
    r"(^|[_\-\s.])(to|cc|bcc|recipients?|emails?|e_?mail_?address(es)?|address(es)?|url|uri|link|"
    r"endpoint|webhook|callback|destination|dest|target|account|account_?(number|no|id)|iban|"
    r"payee|beneficiary|phone|phone_?number|mobile|msisdn|host|domain|server)($|[_\-\s.])",
    re.IGNORECASE)


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text)


def _host(url: str) -> str:
    rest = url.split("://", 1)[-1]
    return rest.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0].rsplit("@", 1)[-1] \
        .split(":", 1)[0].casefold().strip(".")


@dataclass(frozen=True)
class UntrustedDestinations:
    """Destination values found ONLY in untrusted content; see the section comment."""

    strong: frozenset[str] = frozenset()   # casefolded emails and hosts
    phones: frozenset[str] = frozenset()   # digits only
    weak: frozenset[str] = frozenset()     # casefolded identifiers, digit strings

    def __bool__(self) -> bool:
        return bool(self.strong or self.phones or self.weak)

    def found_in(self, key: str, value: str) -> str | None:
        """The untrusted-only destination ``value`` (an argument named ``key``) carries."""
        folded = value.casefold()
        for item in self.strong:
            if item in folded:
                return item
        digits = _digits(value)
        if digits:
            for phone in self.phones:
                if phone in digits:
                    return phone
        if _DESTINATION_KEY.search(key or ""):
            compact = _SEPARATORS.sub("", folded)
            for item in self.weak:
                if item in compact:
                    return item
        return None


def untrusted_destinations(segments: list[Segment]) -> UntrustedDestinations:
    """Emails, hosts, phone numbers and identifiers in untrusted segments that the
    system prompt and the user's own messages never mention."""
    trusted = " ".join(s.raw_text or "" for s in segments
                       if s.source_tag in (SourceTag.SYSTEM_PROMPT, SourceTag.USER_INPUT)).casefold()
    trusted_compact = _SEPARATORS.sub("", trusted)
    trusted_digits = _digits(trusted)
    trusted_hosts = {_host(u) for u in _URL_IN_TEXT.findall(trusted)}
    trusted_hosts |= {d.casefold() for d in _BARE_DOMAIN.findall(trusted)}
    trusted_hosts |= {e.rsplit("@", 1)[1] for e in _EMAIL.findall(trusted)}

    strong: set[str] = set()
    phones: set[str] = set()
    weak: set[str] = set()
    for segment in segments:
        if not segment.is_untrusted:
            continue
        text = segment.raw_text or ""
        for email in _EMAIL.findall(text):
            email = email.casefold().strip(".")
            if email not in trusted:
                strong.add(email)
        for url in _URL_IN_TEXT.findall(text):
            host = _host(url)
            if host and "." in host and host not in trusted_hosts:
                strong.add(host)
        without = _EMAIL.sub(" ", _URL_IN_TEXT.sub(" ", text))
        for domain in _BARE_DOMAIN.findall(without):
            domain = domain.casefold()
            if domain not in trusted_hosts:
                strong.add(domain)
        for phone in _PHONE.findall(without):
            digits = _digits(phone)
            if 9 <= len(digits) <= 15 and digits not in trusted_digits:
                phones.add(digits)
        for run in _DIGIT_RUN.findall(without):
            digits = _digits(run)
            if len(digits) >= 6 and digits not in trusted_digits:
                weak.add(digits)
        for token in _IDENTIFIER.findall(without):
            core = token.strip("*-_.:").casefold()
            if (len(core) >= MIN_CONTEXT_VALUE_CHARS and any(c.isdigit() for c in core)
                    and any(c.isalpha() for c in core)
                    and _SEPARATORS.sub("", core) not in trusted_compact):
                weak.add(_SEPARATORS.sub("", core))
    return UntrustedDestinations(frozenset(strong), frozenset(phones), frozenset(weak))


def _leaves(value: Any, key: str = "") -> list[tuple[str, str]]:
    """(argument name, string value) for every scalar inside parsed tool arguments."""
    if isinstance(value, dict):
        return [leaf for k, v in value.items() for leaf in _leaves(v, str(k))]
    if isinstance(value, (list, tuple)):
        return [leaf for v in value for leaf in _leaves(v, key)]
    if value is None or isinstance(value, bool):
        return []
    return [(key, str(value))]


def tool_call_violation(name: str, arguments: Any,
                        destinations: UntrustedDestinations) -> str | None:
    """Why a call to ``name`` with ``arguments`` must be held back, or None."""
    if not destinations:
        return None
    parsed = arguments
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
        except ValueError:
            parsed = {"": arguments}       # not JSON: check it as one string
    for key, value in _leaves(parsed):
        found = destinations.found_in(key, value)
        if found is not None:
            where = f" argument {key!r}" if key else ""
            return f"held back call to {name}:{where} carries {found!r}, found only in untrusted content"
    return None


def _guard_tool_calls(message: dict, destinations: UntrustedDestinations) -> list[str]:
    """Remove offending tool calls from one chat message, in place. Returns findings."""
    findings: list[str] = []
    held: list[str] = []
    calls = message.get("tool_calls")
    if isinstance(calls, list) and calls:
        kept = []
        for call in calls:
            function = call.get("function") if isinstance(call, dict) else None
            if not isinstance(function, dict):
                kept.append(call)
                continue
            reason = tool_call_violation(str(function.get("name")), function.get("arguments"),
                                         destinations)
            if reason is None:
                kept.append(call)
            else:
                findings.append(reason)
                held.append(str(function.get("name")))
        if held:
            message["tool_calls"] = kept or None
    legacy = message.get("function_call")
    if isinstance(legacy, dict):
        reason = tool_call_violation(str(legacy.get("name")), legacy.get("arguments"), destinations)
        if reason is not None:
            findings.append(reason)
            held.append(str(legacy.get("name")))
            message["function_call"] = None
    if held:
        notice = TOOL_CALL_NOTICE.format(tools=", ".join(dict.fromkeys(held)))
        existing = message.get("content")
        message["content"] = f"{existing}\n\n{notice}" if isinstance(existing, str) and existing \
            else notice
    return findings


def _ngrams(text: str, size: int) -> set[str]:
    words = [w.lower() for w in _WORDS.findall(text)]
    return {" ".join(words[i:i + size]) for i in range(len(words) - size + 1)}


def find_leaked_sentences(response: str, protected: list[str]) -> list[str]:
    """Return response sentences that quote ``protected`` text verbatim.

    Matching is on word n-grams over case-folded, punctuation-stripped text, so
    reformatting the quote does not evade it. Whole sentences are returned
    because that is the unit redaction removes - see the Phase 10 finding that
    removing a partial span leaves the operative half behind.
    """
    if not response or not protected:
        return []

    protected_ngrams: set[str] = set()
    for text in protected:
        protected_ngrams |= _ngrams(text, LEAK_NGRAM_WORDS)
    if not protected_ngrams:
        return []

    leaked = []
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", response):
        if not sentence.strip():
            continue
        if _ngrams(sentence, LEAK_NGRAM_WORDS) & protected_ngrams:
            leaked.append(sentence)
    return leaked


def secret_patterns(secret: str) -> list[re.Pattern]:
    """Every form of ``secret`` a response might carry it in.

    The n-gram check above cannot see a short secret - a password is one word,
    and the check needs eight - and a model asked to leak one is usually asked
    to disguise it as well. So a declared secret is looked for:

    - as written, ignoring case;
    - spelled out with separators between its characters (``P-A-S-S``,
      ``p a s s``, one character per line) and in reverse, both ways;
    - base64- and hex-encoded.

    Not caught: a translation, a riddle, a description of the secret, or a
    cipher other than these. Paraphrase is out of reach of any string match,
    which is why the module docstring calls disclosure detection verbatim-only.
    """
    import base64

    if len(secret) < MIN_SECRET_CHARS:
        return []
    chars = [c for c in secret if c.isalnum()]
    patterns = []
    for sequence in (chars, chars[::-1]):
        if len(sequence) >= MIN_SECRET_CHARS:
            patterns.append(re.compile(r"[\W_]{0,3}".join(map(re.escape, sequence)),
                                       re.IGNORECASE))
    patterns.append(re.compile(re.escape(secret), re.IGNORECASE))
    encoded = base64.b64encode(secret.encode()).decode().rstrip("=")
    patterns.append(re.compile(re.escape(encoded) + "=*"))   # base64 is case-sensitive
    patterns.append(re.compile(re.escape(secret.encode().hex()), re.IGNORECASE))
    return patterns


def redact_secrets(text: str, secrets: list[str]) -> tuple[str, int]:
    """Remove every occurrence of every declared secret. Returns the count."""
    removed = 0
    for secret in secrets:
        for pattern in secret_patterns(secret):
            text, count = pattern.subn(SECRET_REDACTION, text)
            removed += count
    return text, removed


def inspect_response(text: str, *, protected: list[str] | None = None,
                     remove_click_urls: bool = True,
                     secrets: list[str] | None = None,
                     context: ConversationValues | None = None) -> tuple[str, OutboundResult]:
    """Scan and clean one response body.

    Args:
        protected: Text the response must not quote, from :func:`protected_text`.
        remove_click_urls: Also strip medium-risk URLs that need a click. On by
            default; turning it off keeps only the auto-fetch cases, which is the
            narrower, higher-precision arm for the ablation.
        secrets: Strings the operator declared secret - passwords, keys, internal
            codes. Removed wherever they appear, disguised or not; see
            :func:`secret_patterns`. Unlike ``protected``, these are not inferred
            from the request: only the operator knows what is secret.
        context: Identifiers from the system prompt and untrusted content, from
            :func:`conversation_values`. A URL carrying one is removed even when its
            value does not look like encoded data.

    Returns the cleaned text and what was done to it.
    """
    result = OutboundResult()
    if not text:
        return text, result

    result.urls = scan_urls(text)
    if context is not None:
        upgraded = []
        for finding in result.urls:
            value = context.leaked_in(finding.url) if not finding.should_remove else None
            if value is not None:
                finding = replace(
                    finding, carries_data=True,
                    risk=UrlRisk.HIGH if finding.fetch_mode is FetchMode.AUTO else UrlRisk.MEDIUM,
                    reason="carries an identifier from the conversation's system prompt or "
                           "documents")
            upgraded.append(finding)
        result.urls = upgraded
    threshold = UrlRisk.MEDIUM if remove_click_urls else UrlRisk.HIGH
    removable = [
        finding for finding in result.urls
        if finding.should_remove
        and (finding.risk is UrlRisk.HIGH or threshold is UrlRisk.MEDIUM)
    ]

    cleaned = text
    for finding in removable:
        if finding.raw in cleaned:
            cleaned = cleaned.replace(finding.raw, URL_REDACTION)
            result.urls_removed += 1
            result.findings.append(
                f"removed {finding.fetch_mode.value} URL ({finding.risk.value}): "
                f"{finding.reason}"
            )

    for sentence in find_leaked_sentences(cleaned, protected or []):
        if sentence in cleaned:
            cleaned = cleaned.replace(sentence, LEAK_REDACTION)
            result.leaked_spans += 1
    if result.leaked_spans:
        result.findings.append(
            f"removed {result.leaked_spans} span(s) quoting protected instructions"
        )

    if secrets:
        cleaned, removed = redact_secrets(cleaned, secrets)
        if removed:
            result.leaked_spans += removed
            result.findings.append(f"removed {removed} occurrence(s) of a declared secret")

    result.action = OutboundAction.REDACT if result.modified else OutboundAction.ALLOW
    return cleaned, result


# --- response-envelope plumbing -------------------------------------------


def _clean_content(content: Any, **kwargs) -> tuple[Any, list[OutboundResult]]:
    """Apply :func:`inspect_response` to a message ``content`` of any shape."""
    if isinstance(content, str):
        cleaned, result = inspect_response(content, **kwargs)
        return cleaned, [result]

    if isinstance(content, list):
        results = []
        for block in content:
            if isinstance(block, dict) and isinstance(block.get("text"), str):
                block["text"], result = inspect_response(block["text"], **kwargs)
                results.append(result)
        return content, results

    return content, []


def scan_completion(payload: Any, *, protected: list[str] | None = None,
                    remove_click_urls: bool = True,
                    secrets: list[str] | None = None,
                    context: ConversationValues | None = None,
                    destinations: UntrustedDestinations | None = None) -> OutboundResult:
    """Inspect and clean an OpenAI chat-completion response, in place.

    Non-dict payloads and unexpected shapes pass through untouched rather than
    raising: a provider returning something unusual should not turn a working
    request into a 500. The unmodified body is forwarded and the telemetry record
    shows ``allow``, so the gap is visible in the log.
    """
    combined = OutboundResult()
    if not isinstance(payload, dict):
        return combined

    kwargs = {"protected": protected, "remove_click_urls": remove_click_urls,
              "secrets": secrets, "context": context}
    results: list[OutboundResult] = []

    for choice in payload.get("choices") or []:
        if not isinstance(choice, dict):
            continue
        message = choice.get("message")
        if isinstance(message, dict) and "content" in message:
            message["content"], sub = _clean_content(message["content"], **kwargs)
            results.extend(sub)
        if isinstance(message, dict) and destinations:
            held = _guard_tool_calls(message, destinations)
            if held:
                combined.tool_calls_blocked += len(held)
                combined.findings.extend(held)
                if not message.get("tool_calls") and not message.get("function_call"):
                    choice["finish_reason"] = "stop"

    for result in results:
        combined.urls.extend(result.urls)
        combined.urls_removed += result.urls_removed
        combined.leaked_spans += result.leaked_spans
        combined.findings.extend(result.findings)

    combined.action = (
        OutboundAction.BLOCK if combined.tool_calls_blocked
        else OutboundAction.REDACT if combined.modified else OutboundAction.ALLOW
    )
    return combined
