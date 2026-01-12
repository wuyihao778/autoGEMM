CXX = clang++

# Select ISA via `make ISA=neon|sve|sme`.
# - neon: default Armv8-A + NEON
# - sve : Armv8.2-A + SVE
# - sme : Armv9.2-A + SME (streaming mode), also supports SVE-style Z/P regs
ISA ?= neon

COMMON_CFLAGS = -O3 -std=c++14 -Wno-implicit-int-float-conversion -Wno-asm-operand-widths -Wno-inline-asm

ifeq ($(ISA),neon)
  ARCH_CFLAGS = -march=armv8-a
else ifeq ($(ISA),sve)
  ARCH_CFLAGS = -march=armv8.2-a+sve
else ifeq ($(ISA),sme)
  ARCH_CFLAGS = -march=armv9.2-a+sme
else
  $(error Unknown ISA '$(ISA)'. Use ISA=neon|sve|sme)
endif

CFLAGS = $(ARCH_CFLAGS) $(COMMON_CFLAGS)
all:
	$(CXX) $(CFLAGS) src/c_file_asm.cpp -o benchmark_kernel
