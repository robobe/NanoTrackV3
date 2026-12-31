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

## Python typing

- Add type hints to every public function and method, including parameters and return values.
- Use `None` explicitly for optional parameters and returns.
- Private helpers may omit annotations when their types are obvious.
- Prefer built-in generics such as `list[str]` and `dict[str, int]`.
- Use `NamedTuple` for public fixed-shape tuple results, with descriptive field names.
