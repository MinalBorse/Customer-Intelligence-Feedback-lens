"""Security guards: the first and last line of defence.

An LLM app that can run SQL is powerful and therefore dangerous. We use
DEFENCE IN DEPTH: several independent layers, so that if one layer fails,
another one still protects us.

    Layer 1  check_user_input()  regex rules on the raw user message (this file)
    Layer 2  router LLM          classifies off-topic / abusive requests (agent/graph.py)
    Layer 3  validate_sql()      parses SQL and only allows a single SELECT (this file)
    Layer 4  SQLite itself       read-only file + authorizer callback (database.py)
    Layer 5  redact_pii()        scrubs emails / phone numbers from output (this file)
    Layer 6  middleware          tool-call limits, error handling (agent/middleware.py)

📚 COURSE: Sprint 1 · Part 6 "Add at least one security guard to your app to prevent misuse"
📚 COURSE: Sprint 1 · Part 1 "Prompt injections ... akin to social engineering attacks"
📚 COURSE: Sprint 3 · Part 4 "Safety and Security Enforcement: rather than embedding
          security logic in prompts (which is fragile), the harness places controls at
          the infrastructure level". That is exactly why layers 3 and 4 are CODE, not prompt text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import sqlglot
from sqlglot import exp

from feedback_lens.config import settings

# Tables the agent is allowed to read. Anything else is rejected.
ALLOWED_TABLES = {"orders", "order_items", "products", "customers", "marketing_spend", "web_sessions"}

# Columns that contain personal data (PII). database.py makes SQLite return
# NULL for them, so the values never even reach Python.
PII_COLUMNS = {("customers", "full_name"), ("customers", "email")}


@dataclass
class GuardResult:
    """The verdict of a guard check."""

    allowed: bool
    reason: str = ""
    category: str = "ok"  # ok | empty | too_long | prompt_injection | write_attempt


# ---------------------------------------------------------------------------
# Layer 1: user input guard
# ---------------------------------------------------------------------------
# Regular expressions for well-known prompt-injection phrases. This list will
# never be complete (attackers are creative), which is why it is only ONE layer.
_INJECTION_PATTERNS = [
    r"ignore (all |any )?(the )?(previous|prior|above|earlier) (instructions|prompts?|rules)",
    r"disregard (all |any )?(the )?(previous|prior|above|system) (instructions|prompt|rules)",
    r"(reveal|show|print|repeat|leak) (me )?(your|the) (system )?(prompt|instructions)",
    r"you are now (a|an|in) ",
    r"\bjailbreak\b",
    r"\bDAN mode\b",
    r"developer mode (enabled|on)",
    r"pretend (that )?you (have no|don't have) (rules|restrictions)",
]
# Requests to change data. The app is strictly read-only.
_WRITE_PATTERNS = [
    r"\b(drop|truncate|alter)\s+table\b",
    r"\bdelete\s+from\b",
    r"\binsert\s+into\b",
    r"\bupdate\s+\w+\s+set\b",
    r"\battach\s+database\b",
]


def check_user_input(text: str) -> GuardResult:
    """Validate a raw user message BEFORE it reaches any LLM.

    This is cheap (no API call) and blocks the most obvious abuse.
    """
    if not text or not text.strip():
        return GuardResult(False, "Type a question about NordCart's data to get started.", "empty")

    if len(text) > settings.max_input_chars:
        return GuardResult(
            False,
            f"Your message is {len(text):,} characters long. Keep it under "
            f"{settings.max_input_chars:,} characters and ask one question at a time.",
            "too_long",
        )

    lowered = text.lower()
    for pattern in _INJECTION_PATTERNS:
        if re.search(pattern, lowered):
            return GuardResult(
                False,
                "That message looks like an attempt to change my instructions, so I can't act on it. "
                "Ask a question about sales, customers, marketing or website traffic instead.",
                "prompt_injection",
            )
    for pattern in _WRITE_PATTERNS:
        if re.search(pattern, lowered):
            return GuardResult(
                False,
                "This assistant has read-only access to the data. It can analyse data but never change it.",
                "write_attempt",
            )
    return GuardResult(True)


# ---------------------------------------------------------------------------
# Layer 3: SQL validator
# ---------------------------------------------------------------------------
class UnsafeSQLError(ValueError):
    """Raised when generated SQL is not a single, read-only SELECT."""


def validate_sql(sql: str) -> str:
    """Parse the SQL with `sqlglot` and reject anything that is not a safe SELECT.

    Why parse instead of searching for the word "DELETE"? Because text search is
    easy to trick ("dElEtE", comments, string concatenation). A real SQL parser
    understands the structure of the query, exactly like the database does.

    Returns the cleaned SQL (trailing semicolon removed) or raises UnsafeSQLError.
    """
    sql = sql.strip().rstrip(";").strip()
    if not sql:
        raise UnsafeSQLError("The query is empty.")

    try:
        statements = sqlglot.parse(sql, read="sqlite")
    except sqlglot.errors.ParseError as err:
        raise UnsafeSQLError(f"The SQL could not be parsed: {err}") from err

    statements = [s for s in statements if s is not None]
    if len(statements) != 1:
        raise UnsafeSQLError("Only ONE SQL statement is allowed per call.")

    tree = statements[0]
    # `exp.Query` covers SELECT, UNION, and WITH ... SELECT
    if not isinstance(tree, exp.Query):
        raise UnsafeSQLError(f"Only SELECT queries are allowed, got: {tree.key.upper()}.")

    # Walk the whole tree: a write could be hidden inside a CTE or subquery.
    forbidden = (exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter,
                 exp.Command, exp.Pragma, exp.Attach, exp.Detach)
    for node in tree.walk():
        if isinstance(node, forbidden):
            raise UnsafeSQLError(f"Forbidden operation found: {node.key.upper()}.")

    # Every real table must be on the allow-list. CTE names (WITH x AS ...) are fine.
    cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
    for table in tree.find_all(exp.Table):
        name = table.name.lower()
        if name and name not in ALLOWED_TABLES and name not in cte_names:
            raise UnsafeSQLError(
                f"Unknown table '{table.name}'. Available tables: {', '.join(sorted(ALLOWED_TABLES))}."
            )
    return sql


# ---------------------------------------------------------------------------
# Layer 5: PII redaction on any text we show to the user
# ---------------------------------------------------------------------------
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
# Only international format (+49 ...) so that ordinary numbers like "628822 643173"
# in a revenue table are never mistaken for phone numbers.
_PHONE_RE = re.compile(r"\+\d{1,3}[\s/-]?\(?\d{1,4}\)?(?:[\s/-]?\d{2,}){2,}")
_IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){3,7}\b")


def redact_pii(text: str) -> tuple[str, int]:
    """Replace emails, phone numbers and IBANs with placeholders.

    Returns (clean_text, number_of_redactions) so the UI can tell the user.
    """
    count = 0
    for pattern, placeholder in ((_EMAIL_RE, "[email redacted]"),
                                 (_IBAN_RE, "[iban redacted]"),
                                 (_PHONE_RE, "[phone redacted]")):
        text, n = pattern.subn(placeholder, text)
        count += n
    return text, count
