# Timing-run total query time per method (ascending .dat row order) on a log
# y axis, which shows ratios where a linear axis crushes the fast methods. A
# log axis has no 0, so bars start at the power of ten below the shortest and
# a bar's length is not proportional to its time. Values use value.gp's
# DURATION (`unit`, `scale`/s = TIME_UNIT).
#
#   gnuplot -e "dat='plots/dat/settings_f1000_u1000000_k10_total/USA_f1000_u1000000_k10_ALL.dat'; \
#               out='plots/ALL-settings-total-USA_f1000_u1000000_k10.pdf'; \
#               unit='µs'; scale=1e6; <the sizes>" plots/total.gp
#
# .dat columns: method, total_s. Optional `titles` gives tic labels in row
# order (default the method column; double-quote titles with spaces).

if (!exists("titles")) titles = ""
NAME(row) = (titles eq "" ? strcol("method") : word(titles, row + 1))
load "plots/value.gp"

# The sizes are tools/experiments.py's STYLE["bar"] (figures.py passes them).
eval(sprintf("set terminal pdfcairo size %s font ',%g'", size, font))
XTICFONT = sprintf(",%g", xticfont)
VALUEFONT = sprintf(",%g", valuefont)
set output out
set datafile columnheaders
stats dat using 0 nooutput
set xrange [-0.6:STATS_records - 0.4]
set style fill solid 1.0 border rgb "white"
BOX = 0.7
unset key
set grid ytics lc rgb "#e6e6e6"
set xtics rotate by 45 right nomirror scale 0 font XTICFONT    # no tick marks, which a short bar shows
set ylabel sprintf("time (%s)", unit)

T(c) = column(c) * scale
# The axis: from the power of ten below the shortest bar to where the
# longest leaves ROOM of the plot's height above it for its value.
stats dat using (T("total_s")) nooutput
LF = ceil(log10(STATS_min)) - 1
BASE = 10.0 ** LF
ROOM = 0.15
HI = 10.0 ** (LF + (log10(STATS_max) - LF) / (1 - ROOM))
set logscale y 10
set yrange [BASE:HI]
# Explicit base-tic label (paired.gp).
set ytics ("" BASE)
set label 1 sprintf("10^{%d}", LF) at graph 0, graph 0 right offset character -1,0 front
do for [d=LF + 1:int(floor(log10(HI)))] {
    set ytics add (sprintf("10^{%d}", d) 10.0 ** d)
}

plot dat using 0:(BASE):($0 - BOX / 2):($0 + BOX / 2):(BASE):(T("total_s")):xtic(NAME(int(column(0)))) \
         with boxxyerror lc rgb "#555555", \
     ''  using 0:(T("total_s")):(DURATION(T("total_s"))) with labels center offset 0,0.7 font VALUEFONT
