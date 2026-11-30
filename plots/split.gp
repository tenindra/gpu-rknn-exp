# Mirrored phase bars per axis value (--phases run; host clock: filter is
# host work, all GPU work is in verify): verify up (solid), filter down
# (lighter), on one shared linear scale from 0 (asymmetric limits allowed,
# positive tics and labels in `unit`, `scale` per second; slivers stay
# labelled). Methods keep .dat order across groups.
#
#   gnuplot -e "dat='plots/dat/vary_users_phases/USA_f1000_k10_HEADLINE.dat'; \
#               out='plots/HEADLINE-vary_users-split-USA_f1000_k10.pdf'; \
#               names='cuda-slice rt-cone-slice cuda-scan-12r cpu-slice rt-rknn'; \
#               colors='#2a78d6 #e41a1c #2ca02c #eda100 #000000'; \
#               textures='1 0 5 4 6'; unit='µs'; scale=1e6; xname='|U|'; \
#               <the sizes>" plots/split.gp
#
# .dat columns: pos (1-bar gap between groups), method, filter_s, verify_s
# (mean seconds), x (group label). `titles`/`textures`: barkey.gp.

N = words(names)
if (!exists("titles")) titles = names
load "plots/value.gp"

# The sizes are tools/experiments.py's STYLE["bar"] (figures.py passes them).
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
T(c) = column(c) * scale
UP(v) = v >= 0 ? v : NaN
DOWN(v) = v >= 0 ? -v : NaN
stats dat using (UP(T("verify_s"))) nooutput
TOP = STATS_max
stats dat using (DOWN(T("filter_s"))) nooutput
BOTTOM = STATS_min
PAD = 0.1 * (TOP - BOTTOM)
set yrange [BOTTOM - PAD : TOP + PAD]    # a first guess; the draw below sets it
set ylabel sprintf("time (%s)", unit)
set arrow from graph 0, first 0 to graph 1, first 0 nohead lc rgb "#333333" front

# A bar per method and half, as one series each so that the key names the
# colour; other methods' rows are left out by an undefined x. Then each
# bar's texture over it.
plot for [i=1:N] dat using (strcol("method") eq word(names, i) ? column("pos") : NaN):(0) \
         :(column("pos") - BOX / 2):(column("pos") + BOX / 2):(0):(UP(T("verify_s"))) \
         with boxxyerror lc rgb word(colors, i) title word(titles, i), \
     for [i=1:N] dat using (strcol("method") eq word(names, i) ? column("pos") : NaN):(0) \
         :(column("pos") - BOX / 2):(column("pos") + BOX / 2):(DOWN(T("filter_s"))):(0) \
         with boxxyerror lc rgb word(colors, i) fs transparent solid 0.6 border rgb "white" notitle, \
     for [i=1:N] dat using (strcol("method") eq word(names, i) ? column("pos") : NaN):(0) \
         :(column("pos") - BOX / 2):(column("pos") + BOX / 2):(0):(UP(T("verify_s"))) \
         with boxxyerror lc rgb "white" fs transparent pattern TEX(i) noborder notitle, \
     for [i=1:N] dat using (strcol("method") eq word(names, i) ? column("pos") : NaN):(0) \
         :(column("pos") - BOX / 2):(column("pos") + BOX / 2):(DOWN(T("filter_s"))):(0) \
         with boxxyerror lc rgb "white" fs transparent pattern TEX(i) noborder notitle, \
     dat using "pos":(UP(T("verify_s"))):(DURATION(T("verify_s"))) with labels rotate by 90 left \
         offset 0,0.3 font VALUEFONT boxed notitle, \
     dat using "pos":(DOWN(T("filter_s"))):(DURATION(T("filter_s"))) with labels rotate by 90 right \
         offset 0,-0.3 font VALUEFONT boxed notitle, \
     @XTICS

# The values run vertically from the bars' ends, and the axis spans the
# furthest any bar and its own value reach, up and down: a value's length
# is a share of the plot's height as the first draw measured it (in
# points; a digit is about 0.6 of the font's size, and two characters more
# cover the offset and the box), so in time a share of the span. A shorter
# bar's label can still extend past the bar range (e.g. a small filter time
# below zero), so the span is found from every bar by iteration from the bars
# alone: each step lengthens it no more than the values' share, under 1.
PLOT_H = GPVAL_TERM_YMAX - GPVAL_TERM_YMIN
K = 0.6 * valuefont / PLOT_H
H = TOP - BOTTOM
set yrange [*:*]    # include label ends beyond the first draw's range in stats
do for [i=1:100] {
    stats dat using (UP(T("verify_s")) + (strlen(DURATION(T("verify_s"))) + 2) * K * H) nooutput
    HI = STATS_max
    stats dat using (DOWN(T("filter_s")) - (strlen(DURATION(T("filter_s"))) + 2) * K * H) nooutput
    LO = STATS_min
    if (abs(HI - LO - H) < 1e-6) { break }
    H = HI - LO
}
set yrange [LO : HI]
# Equally spaced tics on both sides of zero, labelled as durations. Choose
# a 1, 2 or 5 times power-of-ten interval with room for the tic labels.
TARGET = 1.6 * font * (HI - LO) / PLOT_H
UNIT = 10.0 ** floor(log10(TARGET))
R = TARGET / UNIT
STEP = (R <= 1 ? 1 : R <= 2 ? 2 : R <= 5 ? 5 : 10) * UNIT
set ytics ("0" 0)
do for [t=int(ceil(LO / STEP)):int(floor(HI / STEP))] {
    if (t != 0) { set ytics add (sprintf("%g", abs(t * STEP)) t * STEP) }
}
set output out
set multiplot
replot
@KEYTEX
unset multiplot
