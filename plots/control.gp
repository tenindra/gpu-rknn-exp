# POI vs. random-control bar pairs per method (solid POI, lighter random USA
# set of equal |F|) on a log y axis from the power of ten below the shortest
# bar, labelled with value.gp's DURATION and top headroom from paired.gp's
# ROOM.
#
#   gnuplot -e "dat='plots/dat/poi_control/USA_u1000000_k10_HEADLINE.dat'; \
#               out='plots/HEADLINE-poi-control-USA_u1000000_k10.pdf'; \
#               sets='courthouse hospital \"post office\" school'; nfs='2,161 11,417 21,319 160,525'; \
#               unit='µs'; scale=1e6; <names, titles, colors, textures>; \
#               <the sizes>" plots/control.gp
#
# .dat columns: set (0-based), j (method index), method, poi_s, random_s.
# `sets` (double-quote spaces) and `nfs` match `set` order; `titles`/
# `textures`: barkey.gp.

N = words(names)
S = words(sets)
load "plots/value.gp"
# The sizes are tools/experiments.py's STYLE["bar"], with STYLE["control"]
# over them (figures.py passes them).
eval(sprintf("set terminal pdfcairo size %s font ',%g'", size, font))
KEYFONT = sprintf(",%g", keyfont); XTICFONT = sprintf(",%g", xticfont)
VALUEFONT = sprintf(",%g", valuefont)
set output "/dev/null"    # measure the plot before allowing room for the values
set datafile columnheaders
PITCH = 2.4                 # a method's pair of bars and the gap after it
WIDTH = N * PITCH + 1.6     # a set's pairs and the gap after them
XP(c) = column("set") * WIDTH + column("j") * PITCH
XR(c) = XP(0) + 1
set xrange [-0.9 : (S - 1) * WIDTH + (N - 1) * PITCH + 1.9]
set grid ytics lc rgb "#e6e6e6"
XTICS = ""                  # set below, by hand
load "plots/barkey.gp"
set style fill solid 1.0 border rgb "white"
# No opaque label box: bars touch (paired.gp).
BOX = 0.84
set xtics () scale 0 font XTICFONT
do for [i=1:S] {
    set xtics add (sprintf("%s\n|F| = %s", word(sets, i), word(nfs, i)) (i - 1) * WIDTH + ((N - 1) * PITCH + 1) / 2.0)
}
set bmargin 4.5             # two lines of tic labels
set ylabel sprintf("query time (%s)", unit)
T(c) = column(c) * scale
MIN(a, b) = a < b ? a : b
MAX(a, b) = a > b ? a : b
stats dat using (MIN(T("poi_s"), T("random_s"))) nooutput
LF = ceil(log10(STATS_min)) - 1
BASE = 10.0 ** LF
stats dat using (MAX(T("poi_s"), T("random_s"))) nooutput
set logscale y 10
set yrange [BASE:STATS_max * 2]

plot for [i=1:N] dat using (strcol("method") eq word(names, i) ? XP(0) : NaN):(BASE) \
         :(XP(0) - BOX / 2):(XP(0) + BOX / 2):(BASE):(T("poi_s")) \
         with boxxyerror lc rgb word(colors, i) title word(titles, i), \
     for [i=1:N] dat using (strcol("method") eq word(names, i) ? XR(0) : NaN):(BASE) \
         :(XR(0) - BOX / 2):(XR(0) + BOX / 2):(BASE):(T("random_s")) \
         with boxxyerror lc rgb word(colors, i) fs transparent solid 0.45 border rgb "white" notitle, \
     for [i=1:N] dat using (strcol("method") eq word(names, i) ? XP(0) : NaN):(BASE) \
         :(XP(0) - BOX / 2):(XP(0) + BOX / 2):(BASE):(T("poi_s")) \
         with boxxyerror lc rgb "white" fs transparent pattern TEX(i) noborder notitle, \
     for [i=1:N] dat using (strcol("method") eq word(names, i) ? XR(0) : NaN):(BASE) \
         :(XR(0) - BOX / 2):(XR(0) + BOX / 2):(BASE):(T("random_s")) \
         with boxxyerror lc rgb "white" fs transparent pattern TEX(i) noborder notitle, \
     dat using (XP(0)):(T("poi_s")):(DURATION(T("poi_s"))) with labels rotate by 90 left \
         offset 0,0.3 font VALUEFONT notitle, \
     dat using (XR(0)):(T("random_s")):(DURATION(T("random_s"))) with labels rotate by 90 left \
         offset 0,0.3 font VALUEFONT notitle

# The axis's top: where each bar's value fits above it, as paired.gp
# finds it.
PLOT_H = GPVAL_TERM_YMAX - GPVAL_TERM_YMIN
HCHAR = 1.0 * GPVAL_TERM_HCHAR / GPVAL_TERM_SCALE
VCHAR = 1.0 * GPVAL_TERM_VCHAR / GPVAL_TERM_SCALE
LABEL(v) = ((strlen(DURATION(v)) + 1) * HCHAR * valuefont / font + 0.3 * VCHAR) / PLOT_H
ROOM(v) = (log10(v) - LF) / (1 - LABEL(v))
unset logscale y
set yrange [*:*]
stats dat using (MAX(ROOM(T("poi_s")), ROOM(T("random_s")))) nooutput
HI = 10.0 ** (LF + STATS_max)
set logscale y 10
set yrange [BASE:HI]
# Explicit base-tic label (paired.gp).
set ytics ("" BASE)
set label 1 sprintf("10^{%d}", LF) at graph 0, graph 0 right offset character -1,0 front
do for [d=LF + 1:int(floor(log10(HI)))] {
    set ytics add (sprintf("10^{%d}", d) 10.0 ** d)
}
set output out
set multiplot
replot
@KEYTEX
unset multiplot
