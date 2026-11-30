# Stacked total query time per method (timing-run total_s split into filter
# and verify by phases-run shares, not standalone phase times: phases.gp has
# those) on a linear axis from 0 (a log axis exaggerates a stack's lower
# part). Row order is ascending total time; values use value.gp's DURATION
# (`unit`, `scale`/s = TIME_UNIT). Methods lacking a phases run draw grey.
#
#   gnuplot -e "dat='plots/dat/settings_f1000_u1000000_k10_stacked/USA_f1000_u1000000_k10_ALL.dat'; \
#               out='plots/ALL-settings-stacked-USA_f1000_u1000000_k10.pdf'; \
#               unit='µs'; scale=1e6; <the sizes>" plots/stacked.gp
#
# .dat columns: method, total_s, filter_part_s (the total's filter share, in
# seconds). Optional `titles` gives tic labels in row order (default the
# method column; double-quote titles with spaces).

if (!exists("titles")) titles = ""
NAME(row) = (titles eq "" ? strcol("method") : word(titles, row + 1))
load "plots/value.gp"

# The sizes are tools/experiments.py's STYLE["bar"] (figures.py passes them).
eval(sprintf("set terminal pdfcairo size %s font ',%g'", size, font))
KEYFONT = sprintf(",%g", keyfont); XTICFONT = sprintf(",%g", xticfont)
VALUEFONT = sprintf(",%g", valuefont)
set output out
set datafile columnheaders
stats dat using 0 nooutput
set xrange [-0.6:STATS_records - 0.4]
set style fill solid 1.0 border rgb "white"
set boxwidth 0.7
set key left top font KEYFONT
set grid ytics lc rgb "#e6e6e6"
set xtics rotate by 45 right nomirror scale 0 font XTICFONT    # no tick marks, which a short bar shows
set yrange [0:*]
set offsets 0, 0, graph 0.12, 0   # headroom for the values above the tallest bars
set ylabel sprintf("time (%s)", unit)

T(c) = column(c) * scale
SPLIT(c) = T("filter_part_s") == T("filter_part_s")    # false where it is NaN: no phases run
plot dat using 0:(T("total_s")):xtic(NAME(int(column(0)))) with boxes lc rgb "#555555" notitle, \
     ''  using 0:(SPLIT(0) ? T("total_s") : NaN) with boxes lc rgb "#eb6834" title "verify", \
     ''  using 0:(T("filter_part_s")) with boxes lc rgb "#2a78d6" title "filter", \
     ''  using 0:(T("total_s")):(DURATION(T("total_s"))) with labels center offset 0,0.7 font VALUEFONT notitle
