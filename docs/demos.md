# Model benchmark demos

The test uses four local models through DeepSeek Harness in headless mode with full machine access. Each model has one run, except the Qwen4 horse, which needed a second run (see the [Browser OS README](bench/browser-os/README.md)). Each model wrote a single-file "Browser OS" with a taskbar, clock, Start menu, Notes with localStorage, Calculator, Paint and draggable windows. Each model also wrote a low-poly galloping-horse three.js scene.

**Browser OS** — each app has a Paint window that shows "LocalLama" and a heart:

| Inkling-2-Mini | GigaChat4 | Ornith-1.5 | Qwen4 |
|---|---|---|---|
| <img src="bench/browser-os/inkling-2-mini.png" width="420"> | <img src="bench/browser-os/gigachat4.png" width="420"> | <img src="bench/browser-os/ornith.png" width="420"> | <img src="bench/browser-os/qwen4.png" width="420"> |

**Galloping horse** — low-poly three.js scene with a seamless loop, shadows and orbit controls:

| Inkling-2-Mini | GigaChat4 | Ornith-1.5 | Qwen4 |
|---|---|---|---|
| <img src="bench/horse/inkling-2-mini.png" width="420"> | <img src="bench/horse/gigachat4.png" width="420"> | <img src="bench/horse/ornith.png" width="420"> | <img src="bench/horse/qwen4.png" width="420"> |

The harness, prompts and checkers are outside this repository (on the Orin: `/data/tests`, `~/.dsh/profiles`).
