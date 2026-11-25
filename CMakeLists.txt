cmake_minimum_required(VERSION 3.20)
project(RMSNormFusion LANGUAGES C CXX)

find_package(MLIR REQUIRED CONFIG)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
include_directories(SYSTEM ${LLVM_INCLUDE_DIRS} ${MLIR_INCLUDE_DIRS})
add_definitions(${LLVM_DEFINITIONS})

add_executable(rms-opt src/main.cpp src/Match.cpp src/Emit.cpp src/FusePass.cpp)
target_link_libraries(rms-opt PRIVATE
  MLIROptLib MLIRArithDialect MLIRFuncDialect MLIRLinalgDialect
  MLIRMathDialect MLIRMemRefDialect MLIRSCFDialect MLIRTensorDialect)

include(CTest)
if(BUILD_TESTING)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_test(NAME rewrite-legality COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_ir.py
    --driver $<TARGET_FILE:rms-opt>)
  add_test(NAME cpu-parity COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cpu.py
    --driver $<TARGET_FILE:rms-opt>
    --tool-dir "${LLVM_TOOLS_BINARY_DIR}"
    --lib-dir "${LLVM_LIBRARY_DIR}")
  set_tests_properties(rewrite-legality cpu-parity PROPERTIES
    ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_SOURCE_DIR}/scripts")
endif()
