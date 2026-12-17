# Top-level build: the repository holds four model modules, each with its own Makefile.
#
#   make -j12                                          # all four modules
#   make -f engine/inkling/Makefile   -j12             # Inkling-2-Mini  -> build/orinfer
#   make -f engine/gigachat4/Makefile -j12 all full    # GigaChat4       -> build/g4/g4_full
#   make -f engine/ornith/Makefile    -j12 all         # Ornith-1.5      -> build/orn/orn
#   make -f engine/qwen4/Makefile     -j12             # Qwen4-35B-A3B   -> build/q4/q4
#   make -f engine/mistral5/Makefile  -j6              # Mistral 5 Nano  -> build/nc/nc
#
# Any other target (vref, lltmpl, tok_dump, mvbench, ...) belongs to the Inkling module and is forwarded there;
# clean removes the whole build/ tree.

all:
	@$(MAKE) --no-print-directory -f engine/inkling/Makefile all
	@$(MAKE) --no-print-directory -f engine/gigachat4/Makefile all full
	@$(MAKE) --no-print-directory -f engine/ornith/Makefile all
	@$(MAKE) --no-print-directory -f engine/qwen4/Makefile all

ink:
	@$(MAKE) --no-print-directory -f engine/inkling/Makefile all

g4:
	@$(MAKE) --no-print-directory -f engine/gigachat4/Makefile all full

orn:
	@$(MAKE) --no-print-directory -f engine/ornith/Makefile all

q4:
	@$(MAKE) --no-print-directory -f engine/qwen4/Makefile all

nc:
	@$(MAKE) --no-print-directory -f engine/mistral5/Makefile all

clean:
	@$(MAKE) --no-print-directory -f engine/inkling/Makefile clean

%:
	@$(MAKE) --no-print-directory -f engine/inkling/Makefile $@

.PHONY: all ink g4 orn q4 nc clean
