# DSH Browser OS benchmark

Three local models, driven by DeepSeek Harness in headless mode with full machine access, each wrote a
single-file \"Browser OS\" web app (taskbar, clock, Start menu, Notes with localStorage, Calculator, Paint,
draggable windows). Screenshots show each app with its Paint window drawing \"LocalLama\" and a heart.

| file | model | notes |
|---|---|---|
| `inkling-2-mini.png` | Inkling-2-Mini | 13/13 feature checks |
| `gigachat4.png` | GigaChat4-37B | minimal scope + Calculator/Paint added incrementally |
| `ornith.png` | Ornith-1.5-35B | 12/13, drag verified separately |

The harness, prompts and checkers live outside this repository (on the Orin: `/data/tests`, `~/.dsh/profiles`).
