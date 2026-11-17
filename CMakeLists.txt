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
