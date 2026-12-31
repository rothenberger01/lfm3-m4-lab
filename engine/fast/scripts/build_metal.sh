#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
mkdir -p bin
xcrun clang++ -std=c++17 -O3 -mcpu=apple-m1 -dynamiclib src/prepare.cpp -o bin/prepare-next.dylib
mv bin/prepare-next.dylib bin/prepare.dylib
xcrun clang++ -std=c++17 -O3 -mcpu=apple-m1 -dynamiclib src/meta_neon.cpp -o bin/meta_neon-next.dylib
mv bin/meta_neon-next.dylib bin/meta_neon.dylib
xcrun clang++ -std=c++17 -O2 -fobjc-arc -dynamiclib -framework Foundation bench/telemetry.mm -o bin/telemetry-next.dylib
mv bin/telemetry-next.dylib bin/telemetry.dylib
xcrun clang++ -std=c++17 -O3 -fobjc-arc -dynamiclib -framework Foundation -framework Metal -Wl,-U,_PyCapsule_IsValid -Wl,-U,_PyCapsule_GetPointer src/native.mm -o bin/lfm4-next.dylib
mv bin/lfm4-next.dylib bin/lfm4.dylib
xcrun clang++ -std=c++17 -O3 -fobjc-arc -dynamiclib -framework Foundation -framework Metal -Isrc ../scripts/layers/conditional.mm -o bin/conditional-next.dylib
mv bin/conditional-next.dylib bin/conditional.dylib
