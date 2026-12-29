# Repository instructions

## VS Code

- When adding or editing `.vscode/tasks.json`, set the task-level `icon` object with an `id` and a VS Code theme `color`. Keep the task's text label.
- Use these icons for common task types:

  | Task | `icon.id` | `icon.color` |
  | --- | --- | --- |
  | Run | `play` | `terminal.ansiGreen` |
  | Debug | `debug` | `terminal.ansiYellow` |
  | Build | `tools` | `terminal.ansiBlue` |

## Mermaid diagrams

- In sequence-diagram message text, use a comma or `#59;` in place of a bare semicolon, which Mermaid treats as a statement separator.
