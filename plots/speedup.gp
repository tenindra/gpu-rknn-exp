# Speedup bars (baseline mean time / method mean time) per axis value on a
# log y axis from dashed baseline 1: up = faster, down = slower, so equal
# factors have equal length (log has no 0, and linear distorts slowdowns
# into [0, 1]). Axis headroom fits vertical bar values; tics pick the
# densest non-overlapping series (all multiples, 1-2-5, or 10^n).
#
#   gnuplot -e "dat='plots/dat/vary_facilities_speedup/USA_u1000000_k10_RT_PRUNERS.dat'; \
#               out='plots/RT_PRUNERS-vary_facilities-speedup-USA_u1000000_k10.pdf'; \
#               names='rt-cone-sixr rt-cone-12r rt-cone-slice rt-cone-tplpp'; \
#               colors='#6250d6 #2ca02c #e41a1c #eda100'; textures='4 5 0 1'; \
#               xname='|F|'; <the sizes>" plots/speedup.gp
#
# .dat columns: pos (1-bar gap between groups), method, speedup, x (group
# label). `titles`/`textures`: barkey.gp.

N = words(names)
if (!exists("titles")) titles = names
load "plots/value.gp"

# The sizes are STYLE["bar"] with STYLE["speedup"] over it (experiments.py).
eval(sprintf("set terminal pdfcairo size %s font ',%g'", size, font))
KEYFONT = sprintf(",%g", keyfont); XTICFONT = sprintf(",%g", xticfont)
VALUEFONT = sprintf(",%g", valuefont)
set output "/dev/null"    # a first draw, to measure the plot (the end of this file)
set datafile columnheaders
stats dat using "pos" nooutput
set xrange [-0.9:STATS_max + 0.9]
set grid ytics lc rgb "#e6e6e6"
FIRST(c) = int(column("pos")) % (N + 1) == 0
XTICS = 'dat using (column("pos") + (N - 1) / 2.0):(NaN):xtic(FIRST(0) ? sprintf("%s = %s", xname, strcol("x")) : "") notitle'
load "plots/barkey.gp"
set style fill solid 1.0 border rgb "white"
set style textbox opaque noborder
BOX = 0.84
set xtics scale 0 font XTICFONT
S(c) = column("speedup")
# The bars' ends in decades from 1, and their values' lengths in
# characters, above the line at 1 and below it.
stats dat using "speedup" nooutput
TOP = log10(STATS_max > 1 ? STATS_max : 1)
BOTTOM = log10(STATS_min < 1 ? STATS_min : 1)
stats dat using (S(0) >= 1 ? strlen(VALUE(S(0))) : 0) nooutput
LEN_UP = STATS_max
stats dat using (S(0) < 1 ? strlen(VALUE(S(0))) : 0) nooutput
LEN_DOWN = STATS_max
set logscale y
set yrange [10 ** (BOTTOM - 1) : 10 ** (TOP + 1)]    # a first guess; the draw below sets it
set ylabel "speedup"
set arrow from graph 0, first 1 to graph 1, first 1 nohead lc rgb "#555555" dt 2 back

# A bar per method, as one series each so that the key names the colour;
# other methods' rows are left out by an undefined x. Then each bar's
# texture over it.
plot for [i=1:N] dat using (strcol("method") eq word(names, i) ? column("pos") : NaN):(1) \
         :(column("pos") - BOX / 2):(column("pos") + BOX / 2):(S(0) < 1 ? S(0) : 1):(S(0) < 1 ? 1 : S(0)) \
         with boxxyerror lc rgb word(colors, i) title word(titles, i), \
     for [i=1:N] dat using (strcol("method") eq word(names, i) ? column("pos") : NaN):(1) \
         :(column("pos") - BOX / 2):(column("pos") + BOX / 2):(S(0) < 1 ? S(0) : 1):(S(0) < 1 ? 1 : S(0)) \
         with boxxyerror lc rgb "white" fs transparent pattern TEX(i) noborder notitle, \
     dat using "pos":(S(0) >= 1 ? S(0) : NaN):(VALUE(S(0))) with labels rotate by 90 left offset 0,0.3 \
         font VALUEFONT boxed notitle, \
     dat using "pos":(S(0) < 1 ? S(0) : NaN):(VALUE(S(0))) with labels rotate by 90 right offset 0,-0.3 \
         font VALUEFONT boxed notitle, \
     @XTICS

# Vertical-label headroom above/below the bars (paired.gp's LABEL); a side
# with no bars keeps a 0.03 sliver so the line at 1 stays inside the plot.
PLOT_H = GPVAL_TERM_YMAX - GPVAL_TERM_YMIN
HCHAR = 1.0 * GPVAL_TERM_HCHAR / GPVAL_TERM_SCALE
VCHAR = 1.0 * GPVAL_TERM_VCHAR / GPVAL_TERM_SCALE
LABEL(len) = ((len + 1) * HCHAR * valuefont / font + 0.3 * VCHAR) / PLOT_H
ROOM(len) = len > 0 ? LABEL(len) : 0.03
F_UP = ROOM(LEN_UP); F_DOWN = ROOM(LEN_DOWN)
H = (TOP - BOTTOM > 0.05 ? TOP - BOTTOM : 0.05) / (1 - F_UP - F_DOWN)
LO = BOTTOM - F_DOWN * H; HI = TOP + F_UP * H
set yrange [10 ** LO : 10 ** HI]
# The tics: the densest series whose closest two labels are 1.3 lines of
# the tics' font apart, in decades on this axis. Every multiple's closest
# are 9 and 10, 1-2-5's are 1 and 2, whose other multiples are minor tics,
# unlabelled; with the powers alone a decade is too short for those.
GAP = 1.3 * font * (HI - LO) / PLOT_H
SERIES = log10(10.0 / 9) >= GAP ? 1 : (log10(2.0) >= GAP ? 2 : 3)    # every multiple, 1-2-5, the powers
LABELLED(m) = SERIES == 1 || (SERIES == 2 && (m == 2 || m == 5)) || m == 1
set ytics ()
do for [e=floor(LO):ceil(HI)] { do for [m=1:9] {
    V = m * 10.0 ** e
    if (V >= 10 ** LO && V <= 10 ** HI) {
        if (LABELLED(m)) { set ytics add ((SERIES == 3 ? sprintf("10^{%d}", e) : sprintf("%g", V)) V) } \
        else { if (SERIES == 2) { set ytics add ("" V 1) } }
    }
} }
set output out
set multiplot
replot
@KEYTEX
unset multiplot
