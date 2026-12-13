prag_add_module(index DEPENDS prag_core prag_exec)

# The kernel contract rounds each product before adding it. GCC can otherwise
# fuse scalar or AVX multiplication and addition, producing different bits.
# Compile the independent test oracle with the same rounding contract.
if(CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
  set_source_files_properties(kernels.cpp tests/test_index.cpp PROPERTIES
    COMPILE_OPTIONS "-ffp-contract=off")
endif()
