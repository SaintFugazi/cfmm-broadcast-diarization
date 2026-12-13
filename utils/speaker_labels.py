"""Helpers for reading speaker labels such as "Dawn Neesom", "Host / Dawn",
"News Anchor" or "Clip - Andy Burnham".

A label is one of:
  - a clip label: starts with "Clip" (a quoted recording, advert or promo);
  - a named label: contains at least one word that is not a role word
    ("Dawn Neesom", "Host / Dawn", "Jonathan Hall KC");
  - a generic label: only role words ("Host", "News Anchor", "Guest 2", "Unknown").
"""
import re

# Words that describe a role rather than name a person.
ROLE_WORDS = {
    "host", "co-host", "cohost", "anchor", "news", "newsreader", "presenter", "guest",
    "interviewee", "interviewer", "reporter", "correspondent", "caller", "listener",
    "speaker", "voiceover", "voice-over", "voice", "over", "narrator", "unknown",
    "unidentified", "unnamed", "contributor", "commentator", "panelist", "panellist",
    "analyst", "expert", "editor", "journalist", "announcer", "moderator", "audience",
    "member", "crowd", "studio", "male", "female", "man", "woman", "person", "other",
    "political", "business", "sports", "sport", "weather", "continuity", "commercial",
    "advert", "ad", "promo", "the", "a", "an", "of", "and", "first", "second", "third",
}
# Titles and post-nominals: ignored when comparing names ("Jonathan Hall" = "Jonathan Hall KC").
TITLE_WORDS = {
    "kc", "qc", "mp", "mep", "obe", "mbe", "cbe", "dr", "sir", "dame", "lord", "lady",
    "baroness", "professor", "prof", "mr", "mrs", "ms", "miss", "rev", "cllr",
}

_SEPARATORS = re.compile(r"\s[-–—]\s|/|:|\(|\)|,")


def is_clip(label) -> bool:
    return bool(label) and str(label).strip().lower().startswith("clip")


def name_tokens(label) -> tuple:
    """The words of a label that name a person, lower-cased, without role words or titles.
    Empty for generic and clip labels."""
    if not label or is_clip(label):
        return ()
    tokens = []
    for part in _SEPARATORS.split(str(label)):
        for word in part.split():
            word = word.strip(".'\"").lower()
            if not word or word.isdigit() or word in ROLE_WORDS or word in TITLE_WORDS:
                continue
            tokens.append(word)
    return tuple(tokens)


def is_generic(label) -> bool:
    """True for a label that names no one: empty, "Host", "News Anchor", "Guest 2", "Unknown"."""
    return not is_clip(label) and not name_tokens(label)


def merge_same_person(labels) -> dict:
    """Map each label in one window to the fullest label for the same person.

    A label is merged into another when its name words are a subset of the other's
    ("Ali" -> "Ali Fortescue", "Host / Dawn" -> "Dawn Neesom",
    "Jonathan Hall" -> "Jonathan Hall KC"), and only when that fuller name is the only
    candidate: "Ali" stays as it is if the window has both "Ali Fortescue" and "Ali Khan".
    Clip and generic labels are never merged. Returns {label: merged_label} for the
    labels that change.
    """
    named = {}
    for label in labels:
        tokens = name_tokens(label)
        if tokens:
            named[label] = tokens

    mapping = {}
    for label, tokens in named.items():
        wanted = set(tokens)
        fuller = {frozenset(t) for o, t in named.items() if wanted < set(t)}
        if fuller:
            # The fullest names that contain this one; more than one person is ambiguous.
            biggest = {f for f in fuller if not any(f < g for g in fuller)}
            if len(biggest) != 1:
                continue
            target = biggest.pop()
        else:
            target = frozenset(wanted)
        # Among labels naming that person, use the longest wording
        # ("Jonathan Hall" and "Jonathan Hall KC" -> "Jonathan Hall KC").
        same = [o for o, t in named.items() if frozenset(t) == target]
        best = max(same, key=lambda c: (len(c), c))
        if best != label:
            mapping[label] = best
    return mapping
