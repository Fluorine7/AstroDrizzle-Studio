# Build-time tools only. The installed .app contains no Python dependency.
find_package(Python3 3.9 REQUIRED COMPONENTS Interpreter)
set(mac_packager "${CMAKE_CURRENT_LIST_DIR}/mac_bundle.py")
install(CODE "
    execute_process(COMMAND
        \"${Python3_EXECUTABLE}\" \"${mac_packager}\"
        \"$<TARGET_BUNDLE_DIR:AstroDrizzle>\"
        \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/AstroDrizzle.app\"
        \"${CMAKE_OSX_DEPLOYMENT_TARGET}\"
        \"$<TARGET_FILE:Qt6::macdeployqt>\"
        \"$<TARGET_FILE:Qt6::QCocoaIntegrationPlugin>\"
        \"$<TARGET_FILE:Qt6::QOffscreenIntegrationPlugin>\"
        \"$<TARGET_FILE:Qt6::QMacStylePlugin>\"
        COMMAND_ERROR_IS_FATAL ANY)
")
