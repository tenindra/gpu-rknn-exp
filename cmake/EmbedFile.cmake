# Script mode: cmake -DIN=<file> -DOUT=<file.cpp> -DSYMBOL=<name> -P EmbedFile.cmake
# Writes rknn_ir_<SYMBOL>[] and rknn_ir_<SYMBOL>_size with external linkage.
file(READ "${IN}" hex HEX)
string(LENGTH "${hex}" hex_len)
math(EXPR size "${hex_len} / 2")
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," bytes "${hex}")
# The trailing 0x00 keeps the array non-empty; it is not counted in _size.
file(WRITE "${OUT}"
  "// Generated from ${IN} by cmake/EmbedFile.cmake. Do not edit.\n"
  "#include <cstddef>\n"
  "extern const unsigned char rknn_ir_${SYMBOL}[] = {${bytes}0x00};\n"
  "extern const std::size_t rknn_ir_${SYMBOL}_size = ${size};\n")
