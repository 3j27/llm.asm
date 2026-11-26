NASM    := nasm
LD      := ld
OBJCOPY := objcopy
CC      := clang

LDFLAGS := --gc-sections -s -z noexecstack -z noseparate-code
BUILD   := build

# Portable defaults (override on CLI, e.g. make inference FAST_Q8=0)
FAST_Q8 ?= 1
MODEL   ?= models/qwen3-0.6b-q8_0.asmbin
DATA    ?= data/tinyshakespeare.txt
SMP     ?= 16
RAM     ?= 2G
CMDLINE ?=

# Stamp file tracks FAST_Q8 compile-time toggle so toggling rebuilds cleanly
FAST_Q8_STAMP := $(BUILD)/.fast_q8_$(FAST_Q8)

# --- Shared x86-64 NASM modules ---
SHARED_DIR := shared
AFLAGS     := -f elf64 -DFAST_Q8=$(FAST_Q8) -I$(SHARED_DIR)/

# --- Phase 1: Qwen3-0.6B Linux Inference Engine (12 KB static ELF) ---
P1_DIR  := 01-qwen3-inference
TARGET  := $(BUILD)/asm-llm
TEST    := $(BUILD)/test_math

P1_SHARED_OBJS := \
	$(BUILD)/syscalls.o \
	$(BUILD)/math.o \
	$(BUILD)/matmul.o \
	$(BUILD)/threads.o \
	$(BUILD)/tokenizer.o \
	$(BUILD)/transformer.o

P1_OBJS := $(P1_SHARED_OBJS) $(BUILD)/main.o

TEST_OBJS := \
	$(BUILD)/syscalls.o \
	$(BUILD)/math.o \
	$(BUILD)/matmul.o \
	$(BUILD)/test_math.o

# --- Phase 2: Bare-Metal Bootable LLM OS (22 KB Multiboot 1 kernel) ---
P2_DIR     := 02-baremetal-os
OS_BUILD   := $(BUILD)/os
OS_ELF64   := $(OS_BUILD)/asm-llm-os.elf64
OS_ELF     := $(BUILD)/asm-llm-os.elf
OS_ISO     := $(BUILD)/asm-llm-os.iso
OS_AFLAGS  := -f elf64 -DBARE_METAL -DFAST_Q8=$(FAST_Q8) -I$(SHARED_DIR)/ -I$(P2_DIR)/
OS_LDFLAGS := -m elf_x86_64 -T $(P2_DIR)/linker.ld --gc-sections -s -z max-page-size=0x1000 -z noexecstack

OS_OBJS := \
	$(OS_BUILD)/boot.o \
	$(OS_BUILD)/drivers.o \
	$(OS_BUILD)/runtime.o \
	$(OS_BUILD)/smp.o \
	$(OS_BUILD)/kernel.o \
	$(OS_BUILD)/math.o \
	$(OS_BUILD)/matmul.o \
	$(OS_BUILD)/tokenizer.o \
	$(OS_BUILD)/transformer.o

# --- Phase 3: Pure x86-64 Mini-GPT Training & Inference Engine (32 KB ELF) ---
P3_DIR       := 03-minigpt-train
TRAIN_BUILD  := $(BUILD)/train
TRAIN_TARGET := $(BUILD)/asm-gpt-train
TRAIN_AFLAGS := -f elf64 -I$(SHARED_DIR)/ -I$(P3_DIR)/

TRAIN_OBJS := \
	$(BUILD)/syscalls.o \
	$(BUILD)/math.o \
	$(TRAIN_BUILD)/sgemm.o \
	$(TRAIN_BUILD)/kernels.o \
	$(TRAIN_BUILD)/model.o \
	$(TRAIN_BUILD)/tui.o \
	$(TRAIN_BUILD)/main.o

.PHONY: all inference test-math check os os-check os-iso os-run train train-check check-all arm64 arm64-f0 arm64-check clean

all: inference $(TEST) os train

# --- Phase 1 Targets ---
inference: $(TARGET)

test-math: $(TEST)

$(BUILD):
	mkdir -p $(BUILD)

$(FAST_Q8_STAMP): | $(BUILD)
	rm -f $(BUILD)/.fast_q8_* && touch $@

$(BUILD)/%.o: $(SHARED_DIR)/%.asm $(SHARED_DIR)/constants.inc $(FAST_Q8_STAMP) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/main.o: $(P1_DIR)/main.asm $(SHARED_DIR)/constants.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/test_math.o: $(P1_DIR)/test_math.asm $(SHARED_DIR)/constants.inc $(FAST_Q8_STAMP) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(TARGET): $(P1_OBJS)
	$(LD) $(LDFLAGS) $(P1_OBJS) -o $@

$(TEST): $(TEST_OBJS)
	$(LD) $(LDFLAGS) $(TEST_OBJS) -o $@

check: $(TARGET)
	ls -la $(TARGET)
	file $(TARGET)
	readelf -d $(TARGET) || true
	wc -l $(SHARED_DIR)/*.asm $(SHARED_DIR)/*.inc $(P1_DIR)/*.asm

# --- Phase 2 Targets ---
$(OS_BUILD):
	mkdir -p $(OS_BUILD)

$(OS_BUILD)/%.o: $(P2_DIR)/%.asm $(P2_DIR)/os_constants.inc $(SHARED_DIR)/constants.inc $(FAST_Q8_STAMP) | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/math.o: $(SHARED_DIR)/math.asm | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/matmul.o: $(SHARED_DIR)/matmul.asm $(FAST_Q8_STAMP) | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/tokenizer.o: $(SHARED_DIR)/tokenizer.asm $(SHARED_DIR)/constants.inc | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/transformer.o: $(SHARED_DIR)/transformer.asm $(SHARED_DIR)/constants.inc $(FAST_Q8_STAMP) | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_ELF64): $(OS_OBJS) $(P2_DIR)/linker.ld
	$(LD) $(OS_LDFLAGS) $(OS_OBJS) -o $@

$(OS_ELF): $(OS_ELF64)
	$(OBJCOPY) -O elf32-i386 $< $@

os: $(OS_ELF)

os-check: $(OS_ELF)
	ls -la $(OS_ELF)
	file $(OS_ELF)
	readelf -S $(OS_ELF)
	readelf -l $(OS_ELF)
	readelf -d $(OS_ELF) || true
	wc -l $(P2_DIR)/*.asm $(P2_DIR)/*.inc $(P2_DIR)/linker.ld

os-iso: $(OS_ELF)
	bash scripts/mkiso.sh "$(OS_ELF)" "$(MODEL)" "$(OS_ISO)" '$(CMDLINE)'

os-run: $(OS_ELF)
	qemu-system-x86_64 -enable-kvm -cpu host -m $(RAM) -smp $(SMP) \
		-kernel $(OS_ELF) -initrd "$(MODEL)" \
		-append '$(CMDLINE)' -nographic

# --- Phase 3 Targets ---
$(TRAIN_BUILD):
	mkdir -p $(TRAIN_BUILD)

$(TRAIN_BUILD)/%.o: $(P3_DIR)/%.asm $(P3_DIR)/train_constants.inc $(SHARED_DIR)/constants.inc | $(TRAIN_BUILD)
	$(NASM) $(TRAIN_AFLAGS) $< -o $@

$(TRAIN_TARGET): $(TRAIN_OBJS)
	$(LD) $(LDFLAGS) $(TRAIN_OBJS) -o $@

train: $(TRAIN_TARGET)

train-check: $(TRAIN_TARGET)
	ls -la $(TRAIN_TARGET)
	file $(TRAIN_TARGET)
	readelf -d $(TRAIN_TARGET) || true
	readelf -S $(TRAIN_TARGET)
	wc -l $(P3_DIR)/*.asm $(P3_DIR)/*.inc

# --- ARM64 (Apple Silicon) port: pure assembly, GAS syntax via clang ---
# Mach-O objects assembled with clang's integrated assembler; raw Darwin
# BSD syscalls (svc #0x80) + pthread_create/join/nanosleep from libSystem.
A64_DIR     := arm64
A64_TARGET  := $(BUILD)/asm-llm-arm64
A64_TEST    := $(BUILD)/test_math-arm64
A64_F0_DIR  := $(BUILD)/f0
A64_F0      := $(A64_F0_DIR)/asm-llm-arm64
A64_MACOS   := 13.0
A64_CPU     := apple-m1
A64_SDK     := $(shell xcrun --show-sdk-path)
A64_DBGFLAG := $(if $(DBG_STAGE),-DDBG_STAGE=1,)
A64_ASFLAGS := -x assembler-with-cpp -target arm64-apple-macos$(A64_MACOS) \
               -mcpu=$(A64_CPU) -DFAST_Q8=$(FAST_Q8) $(A64_DBGFLAG) -I$(A64_DIR)/
A64_LDFLAGS := -arch arm64 -e _main -lSystem -syslibroot "$(A64_SDK)" \
               -platform_version macos $(A64_MACOS) $(A64_MACOS)

A64_OBJS := \
	$(BUILD)/syscalls-arm64.o \
	$(BUILD)/math-arm64.o \
	$(BUILD)/matmul-arm64.o \
	$(BUILD)/threads-arm64.o \
	$(BUILD)/tokenizer-arm64.o \
	$(BUILD)/transformer-arm64.o \
	$(BUILD)/main-arm64.o

A64_TEST_OBJS := \
	$(BUILD)/syscalls-arm64.o \
	$(BUILD)/math-arm64.o \
	$(BUILD)/matmul-arm64.o \
	$(BUILD)/test_math-arm64.o

# FAST_Q8=0 (legacy exact-FP32) variant lives under build/f0 (own objects:
# the .if FAST_Q8 branches differ, objects must not be mixed across modes)
A64_F0_OBJS := \
	$(A64_F0_DIR)/syscalls-arm64.o \
	$(A64_F0_DIR)/math-arm64.o \
	$(A64_F0_DIR)/matmul-arm64.o \
	$(A64_F0_DIR)/threads-arm64.o \
	$(A64_F0_DIR)/tokenizer-arm64.o \
	$(A64_F0_DIR)/transformer-arm64.o \
	$(A64_F0_DIR)/main-arm64.o

A64_STAMP := $(BUILD)/.arm64_fast_q8_$(FAST_Q8)

arm64: $(A64_TARGET) $(A64_TEST)

arm64-f0: $(A64_F0)

$(A64_STAMP): | $(BUILD)
	rm -f $(BUILD)/.arm64_fast_q8_* && touch $@

$(A64_F0_DIR):
	mkdir -p $(A64_F0_DIR)

$(BUILD)/%-arm64.o: $(A64_DIR)/%.s $(A64_DIR)/constants.inc $(A64_STAMP) | $(BUILD)
	$(CC) $(A64_ASFLAGS) -c $< -o $@

$(A64_F0_DIR)/%-arm64.o: $(A64_DIR)/%.s $(A64_DIR)/constants.inc | $(A64_F0_DIR)
	$(CC) -x assembler-with-cpp -target arm64-apple-macos$(A64_MACOS) -mcpu=$(A64_CPU) \
		-DFAST_Q8=0 -I$(A64_DIR)/ -c $< -o $@

$(A64_TARGET): $(A64_OBJS)
	$(LD) $(A64_LDFLAGS) $(A64_OBJS) -o $@

$(A64_TEST): $(A64_TEST_OBJS)
	$(LD) $(A64_LDFLAGS) $(A64_TEST_OBJS) -o $@

$(A64_F0): $(A64_F0_OBJS)
	$(LD) $(A64_LDFLAGS) $(A64_F0_OBJS) -o $@

$(A64_F0_DIR)/test_math-arm64: $(A64_F0_DIR)/syscalls-arm64.o $(A64_F0_DIR)/math-arm64.o $(A64_F0_DIR)/matmul-arm64.o $(A64_F0_DIR)/test_math-arm64.o
	$(LD) $(A64_LDFLAGS) $^ -o $@

# Standalone softmax edge-case harness (n = 1, 5, 12 vs NumPy; see README)
$(BUILD)/test_softmax-arm64: $(BUILD)/syscalls-arm64.o $(BUILD)/math-arm64.o $(BUILD)/test_softmax-arm64.o
	$(LD) $(A64_LDFLAGS) $^ -o $@

arm64-check: $(A64_TARGET) $(A64_TEST) $(A64_F0) $(A64_F0_DIR)/test_math-arm64 $(BUILD)/test_softmax-arm64
	ls -la $(A64_TARGET) $(A64_TEST) $(A64_F0)
	file $(A64_TARGET)
	python3 scripts/test_math.py $(A64_TEST)
	python3 scripts/test_math.py $(A64_F0_DIR)/test_math-arm64
	wc -l $(A64_DIR)/*.s $(A64_DIR)/*.inc

check-all: check os-check train-check arm64-check

clean:
	rm -rf $(BUILD)
