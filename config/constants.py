# Maximum number of consecutive 1-minute clips merged into a single group.
# Caps group length so transcripts sent to the LLM never span impractically long broadcasts.
GROUP_MAX_MINUTES = 5

class RowStatus:
    """URL processing status constants"""
    PENDING = 'PENDING'
    PUNCTUATED = 'PUNCTUATED'
    RELEVANT = 'RELEVANT'
    NOT_RELEVANT = 'NOT RELEVANT'
    SEGMENTED = 'SEGMENTED'
    ATTRIBUTED = 'ATTRIBUTED'
    B_CLASSIFIED = 'B_CLASSIFIED'
    G_CLASSIFIED = 'G_CLASSIFIED'
    FAILED_P = 'FAILED PUNCTUATION'
    FAILED_C = 'FAILED COUNT'
    FAILED_R = 'FAILED RELEVANCE'
    FAILED_S = 'FAILED SEGMENTATION'
    FAILED_A = 'FAILED ATTRIBUTION'
    # Window engine: the group has no text (Critical Mention returned blank minutes). Terminal:
    # no model call, no turns, not a failure, and reruns leave it alone.
    EMPTY = 'EMPTY'

    # --- Retired (kept for back-compat with older databases) ---
    NAMED = 'NAMED'                       # was: name-extraction stage (removed)
    DIARIZED = 'DIARIZED'                 # was: monolithic diarization (split into SEGMENTED+ATTRIBUTED)
    FAILED_N = 'FAILED NAME EXTRACTION'   # was: name-extraction failure
    FAILED_D = 'FAILED DIARIZATION'       # was: diarization failure


class BlockStatus:
    """grouped.block_status / dialogues.block_status markers.

    A non-NULL block_status records that a stage could NOT use the LLM for this row
    because Gemini's non-configurable core safety filter (e.g. PROHIBITED_CONTENT)
    rejected the content. Unlike a FAILED_* status, a blocked row is *terminal*: it
    advances on its normal forward status (so reruns skip it and never re-incur the
    deterministic block), with this column flagging it as degraded for audit / requeue.
    Transient errors (429, timeout) still use FAILED_* and remain retryable.
    """
    PUNCTUATION = 'BLOCKED_PUNCTUATION'      # local punctuation fallback was used
    RELEVANCE = 'BLOCKED_RELEVANCE'          # kept RELEVANT without an LLM verdict
    SEGMENTATION = 'BLOCKED_SEGMENTATION'    # one segment spanning the whole text
    ATTRIBUTION = 'BLOCKED_ATTRIBUTION'      # emitted a single UNKNOWN-speaker turn
    VERIFICATION = 'BLOCKED_VERIFICATION'    # left unverified, excluded from re-check
    WINDOW = 'BLOCKED_WINDOW'                # window engine: one UNKNOWN turn per group

    # --- Retired (kept for back-compat) ---
    NAMES = 'BLOCKED_NAME_EXTRACTION'        # was: name-extraction safety block
    DIARIZATION = 'BLOCKED_DIARIZATION'      # was: monolithic diarization safety block


class PunctuationSource:
    """grouped.punctuation_source: which engine restored a row's punctuation."""
    LLM = 'llm'        # normal Gemini punctuation
    LOCAL = 'local'    # local model fallback after a safety block
    RAW = 'raw'        # neither worked; original unpunctuated text kept
    SOURCE = 'source'  # arrived punctuated from Critical Mention; no LLM call (window engine)

# Local punctuation fallback (used only when the Gemini call is safety-blocked).
LOCAL_PUNCTUATION_MODEL = "kredor/punctuate-all"   # multilingual; backs deepmultilingualpunctuation


# Transcript size classification (token counting) settings.
# The standard diarizer re-emits the whole transcript in its output, so transcripts whose
# token count would push the OUTPUT near the model's generation ceiling must go through the
# indexed diarizer instead (which outputs unit ranges, not text). 3000 input tokens ≈ 3500+
# output tokens after JSON overhead — comfortably under the ~8k output ceiling, with margin.
COUNT_OVER = 'OVER'                  # grouped."count" value: too large for the standard diarizer
COUNT_UNDER = 'UNDER'                # grouped."count" value: safe for the standard diarizer
DIARIZATION_TOKEN_THRESHOLD = 1000   # plain_text token count above which a group is OVER
COUNT_CONCURRENCY = 10               # max simultaneous in-flight count_tokens requests
COUNT_MAX_RETRIES = 5                # retry attempts per row on failure
COUNT_BACKOFF_BASE = 2               # exponential backoff base (seconds)
COUNT_BACKOFF_CAP = 60               # max backoff sleep (seconds)

# Punctuation Restoration Agent settings
PUNCTUATION_CONCURRENCY = 5       # max simultaneous in-flight LLM requests
PUNCTUATION_MAX_RETRIES = 5       # retry attempts per row on failure
PUNCTUATION_BACKOFF_BASE = 2      # exponential backoff base (seconds)
PUNCTUATION_BACKOFF_CAP = 60      # max backoff sleep (seconds)

# Relevance Filter (news vs. non-news) LLM agent settings
RELEVANCE_CONCURRENCY = 5            # max simultaneous in-flight LLM requests
RELEVANCE_MAX_RETRIES = 5           # retry attempts per chunk on failure
RELEVANCE_BACKOFF_BASE = 2          # exponential backoff base (seconds)
RELEVANCE_BACKOFF_CAP = 60          # max backoff sleep (seconds)
RELEVANCE_CHUNK_SIZE = 10           # groups bundled per LLM call
RELEVANCE_DELETE_THRESHOLD = 0.8    # min confidence to mark a group NOT_RELEVANT
RELEVANCE_CACHE_TTL = "1800s"       # cache lifetime spanning the relevance run

# Allowlist of keywords that ALWAYS force a group to be kept as RELEVANT, regardless of its
# surface topic. Used both by the deterministic pre-scan in RelevanceAgent AND injected into the
# relevance prompt (single source of truth). Matched case-insensitively on word boundaries.
RELEVANCE_KEYWORDS = [
    "Islam", "Islamic", "Islamophobic", "Islamophobia", "Islamist", "Islamists", "Islamism",
    "Muslim", "Muslims", "Moslem",
    "Jihad", "Jihadist", "Jihadists", "Jihadi", "Jihadis", "Jihadism",
    "Mujaheddin", "Mujahedin",
    "Koran", "Quran", "Qur'an",
    "Sharia", "Shariah", "Shari'a",
    "Headscarf", "Niqab", "Burka", "Burkas", "Burqa", "Hijab",
    "Shia", "Shia's", "Shiite", "Shi'ite", "Sunni", "Sunni's",
    "Hadith", "Hadiths",
    "Prophet Muhammad", "Prophet Mohammed",
    "Mosque", "Mosques", "Masjid", "Madrasa", "Madrassa", "Madrassas",
    "Halal", "Allah", "Allah hu Akbar",
    "Eid", "Ramadan", "Ramadhan",
    "Mecca", "Makkah", "Medina", "Madina",
    "Mullah", "Imam", "Imams", "Mufti", "Caliphate",
    "Hajj", "Umrah", "Umra",
    "Ayatollah", "Shaykh", "Fatwa",
    "Mohammedan", "Wahabi", "Wahhabi", "Salafi", "Salafist",
]

# Global Gemini rate-limit strategy (shared by ALL agents via utils/rate_limit.py).
# Tune GEMINI_RPM_LIMIT to your API tier: this is the single lever that paces every agent.
# 10 is conservative and safe even on the free tier — raise it once you know your quota.
GEMINI_RPM_LIMIT = 150          # requests/min budget enforced across each agent's concurrent tasks
RATE_LIMIT_MIN_BACKOFF = 60    # floor (s) for a 429 backoff, so the per-minute quota window resets
RATE_LIMIT_MAX_RETRIES = 8     # retries reserved specifically for rate-limit (429) errors
REQUEST_TIMEOUT = 180          # seconds before a single hung LLM call is cancelled and retried
PUNCTUATION_MAX_CHUNK_CHARS = 8000  # transcripts longer than this are split before punctuating

# Gemini pricing (USD per 1M tokens) — VERIFY against current pricing for your model
GEMINI_INPUT_COST_PER_1M = 0.25
GEMINI_OUTPUT_COST_PER_1M = 1.50

# Context caching: cached input tokens are billed at a fraction of the normal input rate.
# The large, fixed system instruction is cached once per agent run and reused across every
# per-group call, so it isn't re-sent (and re-charged at full rate) on each request.
GEMINI_CACHE_INPUT_DISCOUNT = 0.25   # cached input billed at ~25% of GEMINI_INPUT_COST_PER_1M
DIARIZATION_CACHE_TTL = "1800s"      # cache lifetime spanning the diarization run
VERIFICATION_CACHE_TTL = "1800s"     # cache lifetime spanning the verification run

# NER (person-name extraction) settings
NER_MODEL_NAME = "dslim/bert-base-NER"
NER_BATCH_SIZE = 32
NER_MAX_LENGTH = 512
NER_DEVICE = None                  # None → auto: cuda if available else cpu

# Who/Why (role + context) LLM agent settings
NAME_EXTRACTION_CONCURRENCY = 5    # max simultaneous in-flight LLM requests
NAME_EXTRACTION_MAX_RETRIES = 5    # retry attempts per chunk on failure
NAME_EXTRACTION_BACKOFF_BASE = 2   # exponential backoff base (seconds)
NAME_EXTRACTION_BACKOFF_CAP = 60   # max backoff sleep (seconds)
WHO_AND_WHY_CHUNK_SIZE = 20        # person-entries bundled per LLM request

# BERT segment classification (change-of-speaker) settings
BERT_MODEL_NAME = "microsoft/deberta-v3-base"       # base architecture for the checkpoint
BERT_CHECKPOINT_PATH = "model/best_deberta_checkpoint.pt"
BERT_NUM_LABELS = 2
BERT_MAX_LENGTH = 512
BERT_BATCH_SIZE = 32
BERT_DEVICE = None                                  # None → auto: cuda if available else cpu

# Group-level diarization (whole-group LLM agent) settings
DIARIZATION_CONCURRENCY = 5            # max simultaneous in-flight LLM requests
DIARIZATION_MAX_RETRIES = 5            # retry attempts per group on failure
DIARIZATION_BACKOFF_BASE = 2           # exponential backoff base (seconds)
DIARIZATION_BACKOFF_CAP = 60           # max backoff sleep (seconds)

# Step 6 — Segmentation (split a group into speaker-change segments; no attribution).
# UNDER groups echo verbatim spans; OVER groups return unit-index ranges (indexed agent).
SEGMENTATION_CONCURRENCY = 5           # max simultaneous in-flight LLM requests
SEGMENTATION_MAX_RETRIES = 5           # retry attempts per group on failure
SEGMENTATION_BACKOFF_BASE = 2          # exponential backoff base (seconds)
SEGMENTATION_BACKOFF_CAP = 60          # max backoff sleep (seconds)
SEGMENTATION_CACHE_TTL = "1800s"       # context-cache lifetime spanning the segmentation run

# Step 7 — Attribution (assign speaker/role, clean text, per-turn confidence).
ATTRIBUTION_CONCURRENCY = 5            # max simultaneous in-flight LLM requests
ATTRIBUTION_MAX_RETRIES = 5            # retry attempts per group on failure
ATTRIBUTION_BACKOFF_BASE = 2           # exponential backoff base (seconds)
ATTRIBUTION_BACKOFF_CAP = 60           # max backoff sleep (seconds)
ATTRIBUTION_CACHE_TTL = "1800s"        # context-cache lifetime spanning the attribution run
# OVER groups: attribute at most this many segments per LLM call so the cleaned-text
# output stays under the model's generation ceiling. Turns are concatenated across chunks.
ATTRIBUTION_OVER_CHUNK_SEGMENTS = 40

# --------------------------------------------------------------------------------------- #
# Window engine (main.py --engine window): one LLM call per chunk of a programme.
# The model sees numbered sentence units and returns a speaker roster plus unit RANGES per
# turn; turn text is rebuilt verbatim from the units, so output tokens stay small and quotes
# match the Critical Mention source exactly.
# --------------------------------------------------------------------------------------- #
# Bake-off 2026-12-22 (eval/bakeoff.py, 3.1 Flash-Lite, Dec 2026 sample): smaller chunks find
# far more speaker changes (boundary F1 within one unit: 30 min 0.74, 15 min 0.80, 10 min 0.83,
# 5 min 0.88) at roughly double the cost of 30-minute chunks; 5 minutes = one group per call.
# A 30-minute read-only lead-in then recovers names lost to the short chunks (name accuracy
# 5-min lead-in 0.71, 15-min 0.75, 30-min 0.80) for about 14% more cost ($0.069 vs $0.060 per
# broadcast hour realtime; half that in batch). Lead-in is input-only, the cheapest token.
WINDOW_MAX_MINUTES = 5           # minutes of transcript per LLM call (one programme chunk)
WINDOW_CONTEXT_MINUTES = 30      # preceding minutes shown read-only, so names carry over
WINDOW_UNIT_MAX_WORDS = 50       # sentence units longer than this are split at commas
WINDOW_CONCURRENCY = 5           # realtime mode: simultaneous in-flight requests
WINDOW_MAX_RETRIES = 5           # realtime mode: transient retries per chunk
WINDOW_BACKOFF_BASE = 2
WINDOW_BACKOFF_CAP = 60
WINDOW_MAX_OUTPUT_TOKENS = 16384 # ranges + roster only; a 30-minute chunk needs ~1-3k
# Gemini 3 "thinking" is billed as output. "" = model default; else MINIMAL/LOW/MEDIUM/HIGH
# (not every model accepts every level). Overridable with GEMINI_THINKING_LEVEL in .env.
WINDOW_THINKING_LEVEL = "LOW"
WINDOW_TEMPERATURE = None        # None = model default
BATCH_POLL_SECONDS = 60          # batch mode: how often to check the job

# Content labels the window engine gives each turn. Nothing is dropped: non-news turns are
# tagged so researchers can filter them out later.
CONTENT_LABELS = ["news", "advert", "promo", "weather", "sport", "other"]

# Punctuation gate: a group is sent for LLM punctuation only if it is long enough to matter
# and has almost no punctuation. 97% of the Dec 2026 export arrived punctuated already.
PUNCTUATION_GATE_MIN_WORDS = 30
PUNCTUATION_GATE_MAX_MARKS_PER_100_WORDS = 1.0   # . ? ! and commas, per 100 words

# Prices (USD per 1M tokens) for cost reports: (input, output incl. thinking).
# VERIFY against https://ai.google.dev/gemini-api/docs/pricing before relying on them.
# Batch API jobs are billed at BATCH_DISCOUNT of these rates.
# Checked 2026-12-21 (Gemini API pricing page, prompts up to 200k tokens).
MODEL_PRICES = {
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3-flash-preview": (0.50, 3.00),
    "gemini-3.1-pro-preview": (2.00, 12.00),
}
BATCH_DISCOUNT = 0.5

# Speaker verification (low-confidence dialogue re-check) settings
VERIFICATION_CONFIDENCE_THRESHOLD = 0.9   # dialogues below this (or NULL) get verified
VERIFICATION_CONCURRENCY = 5              # max simultaneous in-flight LLM requests
VERIFICATION_MAX_RETRIES = 5             # retry attempts per dialogue on failure
VERIFICATION_BACKOFF_BASE = 2            # exponential backoff base (seconds)
VERIFICATION_BACKOFF_CAP = 60            # max backoff sleep (seconds)


# --------------------------------------------------------------------------------------- #
# Discussion finder (pipeline/discussions.py)
# --------------------------------------------------------------------------------------- #
# Runs after export: splits each selected programme into whole discussions (step 1, one call
# per programme), then classifies each discussion's relation to Muslims and Islam under
# config/discussion_definitions.md (step 2, one call per discussion). Piloted on 20 December
# programmes for $1.93 (eval/discussions_pilot.py). By default it runs only on programmes
# with a keyword match (user decision 2026-12-22); --discussions_scope all covers every one.
DISCUSSIONS_SCOPE = "keywords"         # "keywords" (default) or "all"
DISCUSSIONS_THINKING_LEVEL = "MEDIUM"  # temperature is left at the Gemini 3 default (1.0)
DISCUSSIONS_CONCURRENCY = 8            # realtime mode: simultaneous in-flight requests
DISCUSSIONS_MAX_RETRIES = 4            # realtime mode: attempts per call
DISCUSSIONS_REQUEST_TIMEOUT = 600      # seconds; step 1 reads a whole programme (up to ~180k tokens)
DISCUSSIONS_SEGMENT_MAX_OUTPUT_TOKENS = 65536
DISCUSSIONS_CLASSIFY_MAX_OUTPUT_TOKENS = 8192
DISCUSSIONS_RESEGMENT_MINUTES = 90     # a segment longer than this is split again on its own
                                      # (Dec 2026: one 1,565-turn programme came back with a
                                      # 9-hour last segment); at most 3 rounds
