# VALUE(v): a number as a bar figure writes it on a bar, to two significant
# figures and never with an exponent, which "%.2g" alone switches to from
# 100 up (104.9 as 1e+02) and under 0.0001. Loaded by the bar figures'
# scripts, which are run from the directory that holds plots/.
VALUE(v) = v >= 99.5 ? sprintf("%.0f", v) \
         : (v > 0 && v < 9.95e-5) ? sprintf(sprintf("%%.%df", 1 - floor(log10(v))), v) \
         : sprintf("%.2g", v)

# DURATION(v): a time as a bar figure writes it on a bar, in whole units
# (experiments.py's TIME_UNIT, microseconds, where a decimal adds little
# and at the values' size reads as a digit): "<1" under half a unit, which
# would round to a 0 beside a bar that is there. Halves round up ("%.0f"
# alone rounds them to even: 0.5 to 0, 2.5 to 2).
DURATION(v) = v < 0.5 ? "<1" : sprintf("%.0f", floor(v + 0.5))
