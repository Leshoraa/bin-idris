cmake_minimum_required(VERSION 3.16)
project(bin-idris LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(PkgConfig REQUIRED)
pkg_check_modules(DEPS REQUIRED
    wayland-client
    wayland-egl
    wayland-cursor
    egl
    glesv2
    cairo
    pangocairo
    gdk-pixbuf-2.0
    xkbcommon
)

find_program(WAYLAND_SCANNER wayland-scanner REQUIRED)

pkg_get_variable(WAYLAND_PROTOCOLS_DIR wayland-protocols pkgdatadir)
if(NOT WAYLAND_PROTOCOLS_DIR OR NOT EXISTS "${WAYLAND_PROTOCOLS_DIR}")
    set(WAYLAND_PROTOCOLS_DIR "/usr/share/wayland-protocols")
endif()

set(PROTO_OUT_DIR "${CMAKE_BINARY_DIR}/protocols")
file(MAKE_DIRECTORY "${PROTO_OUT_DIR}")

function(gen_wayland_protocol NAME XML_PATH)
    set(HDR "${PROTO_OUT_DIR}/${NAME}-client-protocol.h")
    set(SRC "${PROTO_OUT_DIR}/${NAME}-protocol.c")
    add_custom_command(
        OUTPUT "${HDR}"
        COMMAND "${WAYLAND_SCANNER}" client-header "${XML_PATH}" "${HDR}"
        DEPENDS "${XML_PATH}"
        COMMENT "Generating Wayland client header for ${NAME}"
        VERBATIM
    )
    add_custom_command(
        OUTPUT "${SRC}"
        COMMAND "${WAYLAND_SCANNER}" private-code "${XML_PATH}" "${SRC}"
        DEPENDS "${XML_PATH}"
        COMMENT "Generating Wayland protocol code for ${NAME}"
        VERBATIM
    )
    set(PROTO_HEADERS "${PROTO_HEADERS};${HDR}" PARENT_SCOPE)
    set(PROTO_SOURCES "${PROTO_SOURCES};${SRC}" PARENT_SCOPE)
endfunction()

set(PROTO_HEADERS "")
set(PROTO_SOURCES "")

gen_wayland_protocol(wlr-layer-shell-unstable-v1 "${CMAKE_SOURCE_DIR}/protocols/wlr-layer-shell-unstable-v1.xml")
gen_wayland_protocol(xdg-shell "${WAYLAND_PROTOCOLS_DIR}/stable/xdg-shell/xdg-shell.xml")
gen_wayland_protocol(viewporter "${WAYLAND_PROTOCOLS_DIR}/stable/viewporter/viewporter.xml")
gen_wayland_protocol(fractional-scale-v1 "${WAYLAND_PROTOCOLS_DIR}/staging/fractional-scale/fractional-scale-v1.xml")
gen_wayland_protocol(ext-foreign-toplevel-list-v1 "${WAYLAND_PROTOCOLS_DIR}/staging/ext-foreign-toplevel-list/ext-foreign-toplevel-list-v1.xml")
gen_wayland_protocol(ext-image-capture-source-v1 "${WAYLAND_PROTOCOLS_DIR}/staging/ext-image-capture-source/ext-image-capture-source-v1.xml")
gen_wayland_protocol(ext-image-copy-capture-v1 "${WAYLAND_PROTOCOLS_DIR}/staging/ext-image-copy-capture/ext-image-copy-capture-v1.xml")

add_executable(bin-idris
    src/main.cpp
    src/app.cpp
    src/wallust.cpp
    src/wifi_nmcli.cpp
    src/hypr_ipc.cpp
    src/screencopy.cpp
    src/renderer.cpp
    src/ui_cairo.cpp
    ${PROTO_SOURCES}
    ${PROTO_HEADERS}
)

target_include_directories(bin-idris PRIVATE
    src
    "${PROTO_OUT_DIR}"
    ${DEPS_INCLUDE_DIRS}
)

target_compile_options(bin-idris PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -Wno-unused-parameter>
    $<$<COMPILE_LANGUAGE:C>:-O3 -Wno-unused-parameter>
)

target_link_directories(bin-idris PRIVATE ${DEPS_LIBRARY_DIRS})
target_link_libraries(bin-idris PRIVATE ${DEPS_LIBRARIES} m pthread)

install(TARGETS bin-idris RUNTIME DESTINATION "$ENV{HOME}/.local/bin")
