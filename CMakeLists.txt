cmake_minimum_required(VERSION 3.18)
project(zedskel2_sdk VERSION 1.0.2 LANGUAGES C CXX)

include(GNUInstallDirs)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(ZS2_BUILD_VISUALIZER "Build optional C++ SDL2 + OpenCV desktop visualizer" OFF)
option(ZS2_BUILD_EXAMPLES   "Build C++ SDK quickstart example" ON)
option(ZS2_BUILD_TESTS      "Build C++ offline unit tests" ON)

# Auto-discover official Stereolabs ZED SDK installation if CMAKE_PREFIX_PATH was not passed.
if(DEFINED ENV{ZED_SDK_ROOT_DIR} AND EXISTS "$ENV{ZED_SDK_ROOT_DIR}")
    list(APPEND CMAKE_PREFIX_PATH "$ENV{ZED_SDK_ROOT_DIR}")
endif()
if(WIN32)
    if(EXISTS "C:/Program Files (x86)/ZED SDK")
        list(APPEND CMAKE_PREFIX_PATH "C:/Program Files (x86)/ZED SDK")
    endif()
    if(EXISTS "C:/Program Files/ZED SDK")
        list(APPEND CMAKE_PREFIX_PATH "C:/Program Files/ZED SDK")
    endif()
else()
    if(EXISTS "/usr/local/zed")
        list(APPEND CMAKE_PREFIX_PATH "/usr/local/zed")
    endif()
endif()

find_package(ZED REQUIRED)
find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

if(WIN32)
    set(SDK_RPATH "")
else()
    set(SDK_RPATH "${ZED_LIBRARY_DIR};/usr/local/zed/lib;/usr/local/cuda/lib64;$ORIGIN")
endif()

add_library(zedskel2_sdk SHARED
    src/zedskel2_sdk.cpp
    src/zedskel2_fusion.cpp
)
target_compile_definitions(zedskel2_sdk PRIVATE ZS2_SDK_EXPORTS)
target_include_directories(zedskel2_sdk
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        ${ZED_INCLUDE_DIRS}
        ${CUDAToolkit_INCLUDE_DIRS}
)

if(MSVC)
    target_compile_options(zedskel2_sdk PRIVATE /O2 /W3 /wd4251 /EHsc /utf-8)
    target_compile_definitions(zedskel2_sdk PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
else()
    target_compile_options(zedskel2_sdk PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter)
endif()

if(WIN32)
    target_link_libraries(zedskel2_sdk PRIVATE
        ${ZED_LIBRARIES}
        CUDA::cudart
        Threads::Threads
        psapi
    )
    set_target_properties(zedskel2_sdk PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/bin"
        ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/lib"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/lib"
    )
    foreach(_cfg DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
        set_target_properties(zedskel2_sdk PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY_${_cfg} "${CMAKE_CURRENT_SOURCE_DIR}/bin"
            ARCHIVE_OUTPUT_DIRECTORY_${_cfg} "${CMAKE_CURRENT_SOURCE_DIR}/lib"
            LIBRARY_OUTPUT_DIRECTORY_${_cfg} "${CMAKE_CURRENT_SOURCE_DIR}/lib"
        )
    endforeach()
else()
    target_link_libraries(zedskel2_sdk PRIVATE
        ${ZED_LIBRARIES}
        CUDA::cudart
        Threads::Threads
        ${CMAKE_DL_LIBS}
    )
    set_target_properties(zedskel2_sdk PROPERTIES
        VERSION ${PROJECT_VERSION}
        SOVERSION 1
        BUILD_RPATH "${SDK_RPATH}"
        INSTALL_RPATH "${CMAKE_INSTALL_FULL_LIBDIR};${SDK_RPATH}"
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/lib"
    )

    # Lightweight LD_PRELOAD guard for the Stereolabs ZED SDK 5.x ReSynchronizedQueue
    # stack-local-mutex lost-wakeup bug in INTRA_PROCESS multi-camera Fusion.
    add_library(zedskel2_cond_fix SHARED
        src/zedskel2_cond_fix.c
    )
    target_compile_options(zedskel2_cond_fix PRIVATE -O2 -Wall -Wextra)
    target_link_libraries(zedskel2_cond_fix PRIVATE ${CMAKE_DL_LIBS})
    set_target_properties(zedskel2_cond_fix PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/lib"
    )
    install(TARGETS zedskel2_cond_fix
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    )
endif()

install(TARGETS zedskel2_sdk
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(FILES include/zedskel2_sdk.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

if(ZS2_BUILD_EXAMPLES)
    add_executable(cpp_sdk_demo
        examples/cpp_sdk_demo.cpp
    )
    target_include_directories(cpp_sdk_demo PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    if(MSVC)
        target_compile_options(cpp_sdk_demo PRIVATE /O2 /W3 /EHsc /utf-8)
    else()
        target_compile_options(cpp_sdk_demo PRIVATE -O3 -Wall -Wextra)
    endif()
    target_link_libraries(cpp_sdk_demo PRIVATE zedskel2_sdk Threads::Threads)
    if(WIN32)
        set_target_properties(cpp_sdk_demo PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/bin"
        )
        foreach(_cfg DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
            set_target_properties(cpp_sdk_demo PROPERTIES
                RUNTIME_OUTPUT_DIRECTORY_${_cfg} "${CMAKE_CURRENT_SOURCE_DIR}/bin"
            )
        endforeach()
    else()
        set_target_properties(cpp_sdk_demo PROPERTIES
            BUILD_RPATH "${CMAKE_CURRENT_SOURCE_DIR}/lib;${SDK_RPATH}"
            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/bin"
        )
    endif()
endif()

if(ZS2_BUILD_VISUALIZER)
    find_package(OpenCV REQUIRED COMPONENTS core imgproc highgui imgcodecs)
    add_executable(zedskel2_visualizer
        src/tools/zedskel2_visualizer.cpp
    )
    target_include_directories(zedskel2_visualizer PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        ${OpenCV_INCLUDE_DIRS}
    )
    if(MSVC)
        target_compile_options(zedskel2_visualizer PRIVATE /O2 /W3 /EHsc /utf-8)
    else()
        target_compile_options(zedskel2_visualizer PRIVATE -O3 -Wall -Wextra)
    endif()
    target_link_libraries(zedskel2_visualizer PRIVATE
        zedskel2_sdk
        ${OpenCV_LIBS}
        Threads::Threads
    )
    if(WIN32)
        set_target_properties(zedskel2_visualizer PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/bin"
        )
    else()
        set_target_properties(zedskel2_visualizer PROPERTIES
            BUILD_RPATH "${CMAKE_CURRENT_SOURCE_DIR}/lib;${SDK_RPATH}"
            INSTALL_RPATH "${CMAKE_INSTALL_FULL_LIBDIR};${SDK_RPATH}"
            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/bin"
        )
    endif()
    install(TARGETS zedskel2_visualizer RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

if(ZS2_BUILD_TESTS)
    enable_testing()
    add_executable(test_abi_layout
        tests/test_abi_layout.cpp
    )
    target_include_directories(test_abi_layout PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    if(MSVC)
        target_compile_options(test_abi_layout PRIVATE /O2 /W3 /EHsc /utf-8)
    else()
        target_compile_options(test_abi_layout PRIVATE -O2 -Wall -Wextra)
    endif()
    target_link_libraries(test_abi_layout PRIVATE zedskel2_sdk Threads::Threads)
    if(WIN32)
        set_target_properties(test_abi_layout PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/bin"
        )
        foreach(_cfg DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
            set_target_properties(test_abi_layout PROPERTIES
                RUNTIME_OUTPUT_DIRECTORY_${_cfg} "${CMAKE_CURRENT_SOURCE_DIR}/bin"
            )
        endforeach()
    else()
        set_target_properties(test_abi_layout PROPERTIES
            BUILD_RPATH "${CMAKE_CURRENT_SOURCE_DIR}/lib;${SDK_RPATH}"
            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/bin"
        )
    endif()
    add_test(NAME test_abi_layout COMMAND test_abi_layout)
endif()
