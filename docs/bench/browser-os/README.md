# DSH Browser OS benchmark

Four local models, driven by DeepSeek Harness in headless mode with full machine access, each wrote a
single-file \"Browser OS\" web app (taskbar, clock, Start menu, Notes with localStorage, Calculator, Paint,
draggable windows). Screenshots show each app with its Paint window drawing \"LocalLama\" and a heart.

| file | model | notes |
|---|---|---|
| `inkling-2-mini.png` | Inkling-2-Mini | 13/13 feature checks |
| `gigachat4.png` | GigaChat4-37B | minimal scope + Calculator/Paint added incrementally |
| `ornith.png` | Ornith-1.5-35B | 12/13, drag verified separately |
| `qwen4.png` | Qwen4-35B-A3B | 13/13 feature checks, first run, no follow-up prompts (`browser.txt`; 6 min, 11.9k tokens at 46 t/s, server context 65,536) |

Qwen4 horse (`../horse/qwen4.png`): `horse.txt`, second run, 7/7 checks, no follow-up prompts (8.5 min, 17.4k tokens at
46 t/s); the page was saved as `horse.html` and copied to `index.html` for the checker, as for GigaChat4. The first
run reached the 65,536-token context after 20 min without finishing (the harness profile left no room for context
compaction; its page also passed 7/7).

The harness, prompts and checkers live outside this repository (on the Orin: `/data/tests`, `~/.dsh/profiles`).
