# 0016. Plain messages for every error, and error texts in the log without keys

- **Date:** 2026-12-30
- **Status:** Accepted. Replaces "only the type of an error is logged" in ADR 0015, point 6
- **Requirements:** FR-4, FR-10, NFR-7, NFR-10, UI-6

## Context
- A question that is not valid got FastAPI's technical reply (`loc`, `msg`, `type`).
- For a chapter we don't have, `/ask` searched all chapters (ADR 0012) and only listed the number in
  `unavailable_chapters`. Nothing told the user in words.
- `/ask` logged only the type of an error, so its cause was hard to find. A failed build logged its
  full stack trace, without removing keys.

## Decision
1. **A question that is not valid** gets a 422 with `{"status": "error", "message": "..."}`. Only the
   first problem is shown. A request that cannot be read at all, such as text that is not UTF-8, keeps
   FastAPI's status code 400 and gets the same kind of reply.
2. **Spaces at the ends of a question are removed** before its length is checked, so the question that
   is searched and sent to the LLM has none. A question of only spaces is too short.
3. **A chapter must be 1 or more.** 0 and -1 are mistakes, not chapters we don't have.
4. **`message` in the answer** is a plain sentence for the user, or null. It is set when nothing is
   found, and when a chapter asked for is not included. The status code is still 200.
5. **The log has the text of an error and of its causes**, on one line of at most 500 characters.
   `/ask` logs no stack trace. A failed build does.
6. **Every error text from `/ask`, a build or Chroma goes through `rag/safe_log.py` first.** It
   replaces these with `[removed]`: the `GEMINI_API_KEY` in the settings, anything starting with
   `AIza`, values after names such as `key=`, `token=` and `Bearer`, and 30 or more letters, digits,
   `_` or `-` in a row that have both letters and digits. Keys are removed before a text is shortened,
   because half a key might not be recognised. If the settings cannot be read, only the type is logged.

## Alternatives considered
- **Keep logging only the type:** safest, but "ClientError" does not say what Gemini objected to.
- **Remove only the key in the settings:** misses an old key after `.env` was changed, and keys of
  other services.
- **A filter on the whole log:** covers every line, but also changes the web server's own lines, and
  is harder to test.
- **Refuse a chapter we don't have with an error:** the user would have to ask again, and the answer
  is often in another chapter (ADR 0012).

## Consequences
- Causes can be found in the log without repeating the question.
- Harmless long ids, such as Chroma's collection ids, are removed from error texts too.
- The patterns cannot recognise every possible secret. A short one that is not in the settings and has
  no name such as `key=` in front would be kept.
- Error texts logged anywhere else must also use `error_for_log` or `traceback_for_log`.
