CXX      ?= g++
# ARCH: -march=native for a local x86 build. Official x86 release targets use AVX2; this fork also has an Android ARM64 NEON + DotProd target.
ARCH     ?= -march=native
CXXFLAGS ?= -std=c++20 -O3 $(ARCH) -flto=auto -fno-math-errno -funroll-loops -Wall -Wextra -Wno-unused-parameter
VERSION  ?= 2.0
# Reported by the engine as "id name Skyfury <VERSION>". Release builds also strip symbols (RELEASE_LDFLAGS).
VERSION_FLAG := -DSKYFURY_VERSION=\"$(VERSION)\"
RELEASE_LDFLAGS ?=

ifeq ($(OS),Windows_NT)
  EXE     := .exe
  TARGET  ?= skyfury.exe
  LDFLAGS ?= -static -lz -lpthread
else
  TARGET  ?= skyfury
  LDFLAGS ?= -lz -lpthread
endif

# Clean-up commands follow the shell make actually uses. On Windows, make runs recipes in cmd.exe only when no
# Unix shell is on PATH (it then reports SHELL as a bare "sh.exe"); with Git Bash or MSYS2 it uses sh.
ifeq ($(OS)$(findstring /,$(SHELL)),Windows_NT)
  RM_CMD    := cmd /C "del /Q /F skyfury.exe skyfury skyfury-*.exe embedded_net.o 2>nul || exit 0"
  RMDIR_PGO := cmd /C "rmdir /S /Q pgo_data 2>nul || exit 0"
else
  RM_CMD    := rm -f skyfury skyfury.exe skyfury-* embedded_net.o
  RMDIR_PGO := rm -rf pgo_data
endif

SRCS     := src/main.cpp
HDRS     := src/types.h src/attacks.h src/board.h src/npz_io.h src/nnue.h src/embedded_net.h src/eval.h src/search.h src/openings.h src/selfplay.h

# Embedded default network (.npz compiled into the binary via .incbin).
# Override with EMBED_NET=/path/to/net.npz, or pass EMBED_NET= to build without an embedded net.
EMBED_NET ?= $(if $(wildcard nets/skyfury-net.npz),nets/skyfury-net.npz,)

ifneq ($(strip $(EMBED_NET)),)
  EMBED_FLAGS := -DSKYFURY_HAS_EMBEDDED_NET
  EMBED_OBJ   := embedded_net.o
else
  EMBED_FLAGS :=
  EMBED_OBJ   :=
endif

PGO_NET  ?= $(EMBED_NET)

all: $(TARGET)

embedded_net.o: src/embedded_net.S $(EMBED_NET)
	$(CXX) -c src/embedded_net.S -DSKYFURY_EMBED_NET_FILE=\"$(EMBED_NET)\" -o $@

$(TARGET): $(SRCS) $(HDRS) $(EMBED_OBJ)
	$(CXX) $(CXXFLAGS) $(VERSION_FLAG) $(EMBED_FLAGS) $(SRCS) $(EMBED_OBJ) -o $(TARGET) $(LDFLAGS) $(RELEASE_LDFLAGS)

# Profile-Guided Optimization build (optional; the speed-up depends on compiler and machine, and can be zero).
# Uses ARCH, so the result is tuned for this machine; release binaries do not use PGO. On Windows, keep the
# checkout path short: the profile files mirror the full path, and very long paths silently disable PGO.
pgo: $(SRCS) $(HDRS) $(EMBED_OBJ)
	$(CXX) $(CXXFLAGS) $(EMBED_FLAGS) $(VERSION_FLAG) -fprofile-generate=pgo_data $(SRCS) $(EMBED_OBJ) -o $(TARGET) $(LDFLAGS)
	"$(CURDIR)/$(TARGET)" bench $(if $(strip $(PGO_NET)),--net "$(PGO_NET)",) --depth 7 --repeat 1
	$(CXX) $(CXXFLAGS) $(EMBED_FLAGS) $(VERSION_FLAG) -fprofile-use=pgo_data -fprofile-correction $(SRCS) $(EMBED_OBJ) -o $(TARGET) $(LDFLAGS)
	$(RMDIR_PGO)

# Portable release binaries. All need AVX2 (Intel Haswell 2013+, AMD Zen+).
#   avx2   : x86-64-v3 (AVX2, FMA, BMI1, LZCNT, MOVBE, F16C) without BMI2; for AMD Zen 1/2, where pext is slow
#   bmi2   : full x86-64-v3 incl. BMI2 pext move generation (Intel Haswell+ and AMD Zen 3+)
#   vnni   : bmi2 + AVX-VNNI (Intel 12th gen+ / Alder Lake+, AMD Zen 5): the exact, fastest network arithmetic
#   avx512 : AVX-512 + VNNI (Intel Ice Lake+ / Sapphire Rapids, AMD Zen 4+)
# 'release' builds only the variants we can test here; 'release-avx512' is optional (needs an AVX-512 CPU to test:
# it dies with "Illegal instruction" on CPUs without AVX-512, e.g. Intel 12th-14th gen consumer chips).
release:
	$(MAKE) -B TARGET=skyfury-$(VERSION)-avx2$(EXE)   ARCH="-march=x86-64-v3 -mno-bmi2 -mtune=haswell" RELEASE_LDFLAGS=-s
	$(MAKE) -B TARGET=skyfury-$(VERSION)-bmi2$(EXE)   ARCH="-march=x86-64-v3 -mtune=haswell" RELEASE_LDFLAGS=-s
	$(MAKE) -B TARGET=skyfury-$(VERSION)-vnni$(EXE)   ARCH="-march=x86-64-v3 -mavxvnni -mtune=alderlake" RELEASE_LDFLAGS=-s

release-avx512:
	$(MAKE) -B TARGET=skyfury-$(VERSION)-avx512$(EXE) ARCH="-march=x86-64-v4 -mavx512vnni -mtune=icelake-server" RELEASE_LDFLAGS=-s

# Android ARM64 build for armv8.2-A NEON + DotProd. Supply the NDK clang++ as CXX.
# The repository's nets/skyfury-net.npz is embedded in the resulting standalone engine.
android-neon:
	@test -s nets/skyfury-net.npz || { echo "ERROR: nets/skyfury-net.npz is missing"; exit 1; }
	$(MAKE) -B TARGET=skyfury ARCH="-march=armv8.2-a+dotprod -mtune=cortex-a76" LDFLAGS="-lz" RELEASE_LDFLAGS="-static-libstdc++ -Wl,-z,max-page-size=16384 -s"

clean:
	$(RM_CMD)
	$(RMDIR_PGO)

.PHONY: all pgo release release-avx512 android-neon clean
