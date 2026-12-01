# Claude Code Instructions

Read `chess_engine_planning.md` before starting any new feature.

## Testing and bug checking (do this every time)

After implementing any feature, fix, or change:

1. **Write or update tests** in `tests/` for the new code, covering normal cases,
   edge cases (e.g., castling, en passant, promotion, checkmate, empty/invalid input),
   and anything that previously broke.
2. **Run the full test suite** with `pytest` — not just the new tests — and make sure
   nothing that used to pass is now failing.
3. **Fix failures before moving on.** Don't mark a task done while tests fail,
   and never delete or weaken a test just to make it pass.
4. **Do a quick manual check** of the feature (e.g., run the relevant command or
   launch the GUI briefly) to confirm it actually works, not just that it imports.
5. **Review your own changes for bugs**: off-by-one errors, wrong board perspective
   (White vs. Black), unhandled exceptions, files left open, and paths that would
   break on Mac vs. Windows.
6. **Report at the end** of each task: what you tested, what passed, and any bugs
   found and fixed, or known issues you couldn't fix.
## Subagents

Use subagents when they help, without waiting to be asked:
- Use the Explore subagent to search the codebase before changing code you haven't read.
- Use the Plan subagent before starting a new roadmap phase or any change touching several modules.
- After finishing a feature, use a subagent to review the changes for bugs with fresh eyes,
  separate from the one that wrote the code.
- Don't use subagents for small, single-file edits.
If something is ambiguous or a fix would require changing the design in the
planning doc, ask before proceeding.
