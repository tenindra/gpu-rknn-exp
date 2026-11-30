# Side-by-side filter and verify bars per method (ascending timing-run total
# order) on a linear axis from 0 (no total bar: stacked.gp has timing-run
# totals split by phase shares). Values use value.gp's DURATION (`unit`,
# `scale`/s = TIME_UNIT).
#
#   gnuplot -e "dat='plots/dat/settings_f1000_u1000000_k10_phases/USA_f1000_u1000000_k10_ALL.dat'; \
#               out='plots/ALL-settings-phases-USA_f1000_u1000000_k10.pdf'; \
#               unit='µs'; scale=1e6; <the sizes>" plots/phases.gp
#
# .dat columns: method, filter_s, verify_s. Optional `titles` gives tic
# labels in row order (default the method column; double-quote titles with
# spaces).

if (!exists("titles")) titles = ""
NAME(row) = (titles eq "" ? strcol("method") : word(titles, row + 1))
load "plots/value.gp"

# The sizes are tools/experiments.py's STYLE["bar"] (figures.py passes them).
eval(sprintf("set terminal pdfcairo size %s font ',%g'", size, font))
KEYFONT = sprintf(",%g", keyfont); XTICFONT = sprintf(",%g", xticfont)
VALUEFONT = sprintf(",%g", valuefont)
set output out
set datafile columnheaders
set style data histograms
set style histogram clustered gap 1
set style fill solid 1.0 border rgb "white"
set key left top font KEYFONT
set grid ytics lc rgb "#e6e6e6"
set xtics rotate by 45 right nomirror font XTICFONT
set yrange [0:*]
set offsets 0, 0, graph 0.22, 0   # headroom for the values above the tallest bars
set ylabel sprintf("time (%s)", unit)

# With two series and gap 1, a cluster's bars sit at $0 - 1/6 and $0 + 1/6.
T(c) = column(c) * scale
L(c) = DURATION(T(c))
plot dat using (T("filter_s")):xtic(NAME(int(column(0)))) title "filter" lc rgb "#2a78d6", \
     ''  using (T("verify_s")) title "verify" lc rgb "#eb6834", \
     ''  using ($0 - 1.0 / 6):(T("filter_s")):(L("filter_s")) with labels rotate by 90 left \
         offset 0,0.3 font VALUEFONT notitle, \
     ''  using ($0 + 1.0 / 6):(T("verify_s")):(L("verify_s")) with labels rotate by 90 left \
         offset 0,0.3 font VALUEFONT notitle
