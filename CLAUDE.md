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

If something is ambiguous or a fix would require changing the design in the
planning doc, ask before proceeding.

## Subagents

Use subagents regularly, without waiting to be asked, to keep the main context clean.
Delegate anything that means reading lots of files, long test output, or open-ended
investigation, and have the subagent report back only a short summary.

- **Explore** subagent before changing code you haven't read this session.
- **Plan** subagent before starting each new roadmap phase or any change spanning several modules.
- **test-runner** after every code change.
- **bug-reviewer** after finishing each feature, before committing (fresh eyes, separate from
  whoever wrote the code).
- Do small, single-file edits yourself; don't use subagents for them.

### Creating subagents

- Create a new subagent when a job keeps coming up that no existing one fits. Save it as a
  Markdown file in `.claude/agents/` in the same format as `test-runner.md` and
  `bug-reviewer.md`: `name`, a specific `description` saying when to use it (include
  "Use proactively" when it should run without being asked), the fewest `tools` it needs,
  and a focused system prompt.
- Read-only reviewer/checker agents must not get Edit or Write.
- Don't create near-duplicates; update an existing subagent instead.
- Candidates, created only once actually needed: training-checker, encoding-checker,
  gui-checker, analysis-checker (Phase 6).
- Tell the user whenever a subagent is added or changed, and add a one-line entry to the
  Decisions Log in `chess_engine_planning.md`.
