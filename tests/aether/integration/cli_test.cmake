# Check the exact exit code as well as output: WILL_FAIL would also accept an
# unrelated failure (including a sanitizer finding) for invalid arguments.
execute_process(COMMAND "${CLI}" ${CLI_ARGUMENTS}
    RESULT_VARIABLE exit_code OUTPUT_VARIABLE output ERROR_VARIABLE error
    TIMEOUT 10)
if(NOT "${exit_code}" STREQUAL "${EXPECTED_EXIT}")
    message(FATAL_ERROR "Expected exit ${EXPECTED_EXIT}, got ${exit_code}\n${output}${error}")
endif()
string(FIND "${output}${error}" "${EXPECTED_TEXT}" text_position)
if(text_position EQUAL -1)
    message(FATAL_ERROR "Missing expected text '${EXPECTED_TEXT}'\n${output}${error}")
endif()
