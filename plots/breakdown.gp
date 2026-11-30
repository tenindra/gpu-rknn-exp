# Pruner verification workload per axis value in users per true RkNN
# (InfZone accepts; dashed line at 1). Each bar shows undecided users:
# unconfirmed answer users (1 - accepted, since no pruner rejects answers)
# lighter at the bottom, non-answers solid above. Labels: undecided above
# each bar, unconfirmed answer users below the axis.
#
#   gnuplot -e "dat='plots/dat/vary_facilities_breakdown/USA_u1000000_k10_PRUNERS.dat'; \
#               out='plots/PRUNERS-vary_facilities-breakdown-USA_u1000000_k10.pdf'; \
#               names='sixr 12r slice tplpp'; colors='#6250d6 #2ca02c #e41a1c #eda100'; \
#               textures='4 5 0 1'; xname='|F|'; <the sizes>" plots/breakdown.gp
#
# .dat columns: pos (1-bar gap between groups), pruner, accepted, undecided
# (multiples of answer size), x (group label). `titles`/`textures`: barkey.gp.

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
# The answer users left undecided, 1 less those accepted (no more than the
# users undecided, which it is within rounding).
REMAIN(c) = column("accepted") >= 1 ? 0 : \
    (1 - column("accepted") < column("undecided") ? 1 - column("accepted") : column("undecided"))
stats dat using "undecided" nooutput
TOP = STATS_max
# The values' lengths in characters, above the bars and below the axis.
stats dat using (strlen(VALUE(column("undecided")))) nooutput
LEN_UP = STATS_max
stats dat using (strlen(VALUE(REMAIN(0)))) nooutput
LEN_DOWN = STATS_max
set yrange [-1 : TOP + 1]    # a first guess; the draw below sets it
set grid ytics lc rgb "#e6e6e6"
FIRST(c) = int(column("pos")) % (N + 1) == 0
XTICS = 'dat using (column("pos") + (N - 1) / 2.0):(NaN):xtic(FIRST(0) ? sprintf("%s = %s", xname, strcol("x")) : "") notitle'
load "plots/barkey.gp"
set style fill solid 1.0 border rgb "white"
set style textbox opaque noborder
set boxwidth 0.84
set xtics scale 0 font XTICFONT
set ylabel "users per RkNN"
set arrow from graph 0, first 1 to graph 1, first 1 nohead lc rgb "#555555" dt 2 back
set arrow from graph 0, first 0 to graph 1, first 0 nohead lc rgb "#333333" front

# A bar per pruner, as one series each so that the key names the colour;
# other pruners' rows are left out by an undefined x: solid from the answer
# users up to the users undecided, under it lighter from 0; then each bar's
# texture over both.
BOX = 0.84
plot for [i=1:N] dat using (strcol("pruner") eq word(names, i) ? column("pos") : NaN):(REMAIN(0)) \
         :(column("pos") - BOX / 2):(column("pos") + BOX / 2):(REMAIN(0)):"undecided" \
         with boxxyerror lc rgb word(colors, i) title word(titles, i), \
     for [i=1:N] dat using (strcol("pruner") eq word(names, i) ? column("pos") : NaN):(REMAIN(0)) \
         with boxes lc rgb word(colors, i) fs transparent solid 0.6 border rgb "white" notitle, \
     for [i=1:N] dat using (strcol("pruner") eq word(names, i) ? column("pos") : NaN):(REMAIN(0)) \
         :(column("pos") - BOX / 2):(column("pos") + BOX / 2):(REMAIN(0)):"undecided" \
         with boxxyerror lc rgb "white" fs transparent pattern TEX(i) noborder notitle, \
     for [i=1:N] dat using (strcol("pruner") eq word(names, i) ? column("pos") : NaN):(0) \
         :(column("pos") - BOX / 2):(column("pos") + BOX / 2):(0):(REMAIN(0)) \
         with boxxyerror lc rgb "white" fs transparent pattern TEX(i) noborder notitle, \
     dat using "pos":"undecided":(VALUE(column("undecided"))) with labels rotate by 90 left offset 0,0.3 font VALUEFONT boxed \
         notitle, \
     dat using "pos":(0):(VALUE(REMAIN(0))) with labels rotate by 90 right offset 0,-0.3 font VALUEFONT notitle, \
     @XTICS

# Vertical-label headroom above the tallest bar and below the axis
# (paired.gp's LABEL).
PLOT_H = GPVAL_TERM_YMAX - GPVAL_TERM_YMIN
HCHAR = 1.0 * GPVAL_TERM_HCHAR / GPVAL_TERM_SCALE
VCHAR = 1.0 * GPVAL_TERM_VCHAR / GPVAL_TERM_SCALE
LABEL(len) = ((len + 1) * HCHAR * valuefont / font + 0.3 * VCHAR) / PLOT_H
F_UP = LABEL(LEN_UP)
F_DOWN = LABEL(LEN_DOWN)
H = TOP / (1 - F_UP - F_DOWN)
LOW = -F_DOWN * H
HIGH = TOP + F_UP * H
set yrange [LOW : HIGH]
# The tics: 0 and 1, the answer's size, and above 1 the multiples of the
# first step of 1, 2, 5, 10, 20, ... whose labels are 1.3 of the tics' font
# apart (speedup.gp's spacing). Then the draw.
STEP = 1
while (STEP * PLOT_H / (HIGH - LOW) < 1.3 * font) {
    STEP = (STEP == 2 * 10 ** floor(log10(STEP)) ? 2.5 : 2) * STEP
}
set ytics ("0" 0, "1" 1)
do for [t=1:int(HIGH / STEP)] { if (t * STEP > 1) { set ytics add (sprintf("%g", t * STEP) t * STEP) } }
set output out
set multiplot
replot
@KEYTEX
unset multiplot
