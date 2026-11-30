# At each parameter value, a filter block (lighter) and a verify block
# (solid), each with all methods in the same order, on a log y axis. Each
# bar ends at its own measured phase time and carries that value, from the
# phases run.
#
# Reads split.gp's .dat and options: names, titles, colors, textures, xname,
# unit, scale (the time unit and how many make a second), and STYLE["bar"]
# with STYLE["paired"] over it. Methods keep the data's order in every group,
# sorted by timing-run total at the default point. The blocks are placed
# by position, as the other bar figures' groups are: at each value the
# filter block, a gap of one bar, the verify block, and two bars before the
# next value, whatever the values are. Each block is labelled with its
# phase, each value below them.
# The baseline is the power of ten below the shortest positive phase.
# Both bars start at that cutoff; it is never added to the phase times.

N = words(names)
if (!exists("titles")) titles = names
load "plots/value.gp"
eval(sprintf("set terminal pdfcairo size %s font ',%g'", size, font))
KEYFONT = sprintf(",%g", keyfont); XTICFONT = sprintf(",%g", xticfont)
VALUEFONT = sprintf(",%g", valuefont)
set output "/dev/null"    # measure the plot before allowing room for labels
set datafile columnheaders
# A row's value (its group in the .dat's pos) and method, and its bars' places.
GROUP(c) = int(column("pos")) / (N + 1)
METHOD(c) = int(column("pos")) % (N + 1)
WIDTH = 2 * N + 3
FILTER_X(c) = GROUP(0) * WIDTH + METHOD(0)
VERIFY_X(c) = GROUP(0) * WIDTH + N + 1 + METHOD(0)
stats dat using "pos" nooutput
GROUPS = int(STATS_max) / (N + 1) + 1
set xrange [-0.9 : (GROUPS - 1) * WIDTH + 2 * N + 0.9]
set grid ytics lc rgb "#e6e6e6"
XTICS = 'dat using (GROUP(0) * WIDTH + N):(NaN):xtic(sprintf("%s = %s", xname, strcol("x"))) notitle'
load "plots/barkey.gp"
set style fill solid 1.0 border rgb "white"
# The values have no opaque box behind them, as the other bar figures'
# have to keep their lines from crossing them: here the bars touch, and a
# box wider than its bar would cut into the taller one beside it.
BOX = 0.84
set xtics scale 0 offset 0,-1.3 font XTICFONT
set bmargin 3.5
set ylabel sprintf("time (%s)", unit)
# Two label levels: phase just below its block, parameter value below
# the whole group. Keep the labels outside the bars and their values.
do for [g=0:GROUPS - 1] {
    set label (2 * g + 2) "filter" at first g * WIDTH + (N - 1) / 2.0, graph 0 center offset 0,-0.8 \
        font XTICFONT front
    set label (2 * g + 3) "verify" at first g * WIDTH + N + 1 + (N - 1) / 2.0, graph 0 center offset 0,-0.8 \
        font XTICFONT front
}
T(c) = column(c) >= 0 ? column(c) * scale : NaN
POSMIN(a, b) = a > 0 && b > 0 ? (a < b ? a : b) : (a > 0 ? a : b > 0 ? b : NaN)
stats dat using (POSMIN(T("filter_s"), T("verify_s"))) nooutput
LF = ceil(log10(STATS_min)) - 1
BASE = 10.0 ** LF
CLIP(v) = v > BASE ? v : BASE
stats dat using (T("filter_s") > T("verify_s") ? T("filter_s") : T("verify_s")) nooutput
TOP = STATS_max
set logscale y 10
set yrange [BASE:TOP * 2]
set format y "10^{%L}"

plot for [i=1:N] dat using (strcol("method") eq word(names, i) ? VERIFY_X(0) : NaN):(BASE) \
         :(VERIFY_X(0) - BOX / 2):(VERIFY_X(0) + BOX / 2):(BASE):(CLIP(T("verify_s"))) \
         with boxxyerror lc rgb word(colors, i) title word(titles, i), \
     for [i=1:N] dat using (strcol("method") eq word(names, i) ? FILTER_X(0) : NaN):(BASE) \
         :(FILTER_X(0) - BOX / 2):(FILTER_X(0) + BOX / 2):(BASE):(CLIP(T("filter_s"))) \
         with boxxyerror lc rgb word(colors, i) fs transparent solid 0.6 border rgb "white" notitle, \
     for [i=1:N] dat using (strcol("method") eq word(names, i) ? VERIFY_X(0) : NaN):(BASE) \
         :(VERIFY_X(0) - BOX / 2):(VERIFY_X(0) + BOX / 2):(BASE):(CLIP(T("verify_s"))) \
         with boxxyerror lc rgb "white" fs transparent pattern TEX(i) noborder notitle, \
     for [i=1:N] dat using (strcol("method") eq word(names, i) ? FILTER_X(0) : NaN):(BASE) \
         :(FILTER_X(0) - BOX / 2):(FILTER_X(0) + BOX / 2):(BASE):(CLIP(T("filter_s"))) \
         with boxxyerror lc rgb "white" fs transparent pattern TEX(i) noborder notitle, \
     dat using (FILTER_X(0)):(CLIP(T("filter_s"))):(DURATION(T("filter_s"))) with labels rotate by 90 left \
         offset 0,0.3 font VALUEFONT notitle, \
     dat using (VERIFY_X(0)):(CLIP(T("verify_s"))):(DURATION(T("verify_s"))) with labels rotate by 90 left \
         offset 0,0.3 font VALUEFONT notitle, \
     @XTICS
# (Every row of a value gives its label at the same place, where gnuplot
# keeps one; an empty label from all but the first, as the other bar
# figures give, would replace it there.)

# Each bar gets room for its own label above it. LABEL is the label's
# length as a fraction of the plot's height, from the sizes gnuplot
# reports for the axis font (pdfcairo draws text smaller than its nominal
# size): a character of it, scaled to the value font, a digit, and one
# more to spare, then the label's offset, 0.3 of a line. ROOM is
# the decades above BASE that put the bar's top that fraction below the
# axis's end. Each phase is measured independently. stats skips values
# outside the y range, so the range is cleared first.
PLOT_H = GPVAL_TERM_YMAX - GPVAL_TERM_YMIN
HCHAR = 1.0 * GPVAL_TERM_HCHAR / GPVAL_TERM_SCALE
VCHAR = 1.0 * GPVAL_TERM_VCHAR / GPVAL_TERM_SCALE
LABEL(v) = ((strlen(DURATION(v)) + 1) * HCHAR * valuefont / font + 0.3 * VCHAR) / PLOT_H
unset logscale y
set yrange [*:*]
ROOM(v) = (log10(CLIP(v)) - LF) / (1 - LABEL(v))
stats dat using (ROOM(T("filter_s")) > ROOM(T("verify_s")) ? ROOM(T("filter_s")) : ROOM(T("verify_s"))) nooutput
HI = 10.0 ** (LF + STATS_max)
set logscale y 10
set yrange [BASE:HI]
# Gnuplot can suppress a log-axis endpoint's tic label. Place the cutoff
# label explicitly so the positive baseline is always identified.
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
