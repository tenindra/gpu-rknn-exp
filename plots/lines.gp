# Line figures: plot `names` (space-separated .dat columns) against col 1,
# styled by `colors` and pdfcairo point types `points` (figures.py `looks`,
# so a line keeps a second cue beside its colour and no two lines look
# alike), with STYLE["line"] sizes (size, font, xticfont, keyfont,
# keyspacing, linewidth, pointsize; half-column canvas):
#
#   gnuplot -e "dat='plots/dat/vary_k/USA_f1000_u1000000.dat'; \
#               out='plots/SLICE-vary_k-time-USA_f1000_u1000000.pdf'; \
#               names='cpu-slice cuda-slice cuda-scan-slice rt-cone-slice'; \
#               colors='#2a78d6 #eb6834 #1baf7a #eda100'; points='7 5 9 13'; \
#               ylab='query time (µs)'; scale=1e6; <the sizes>" plots/lines.gp
#
# Options:
#   Axes/data: xlab ("k"), logx=1 + xfmt (decade axis), xtics (comma list of
#     the only x tics, the k values tested; the axis then spans the data),
#     ylab (""), scale (1), logy (1), titles (key labels; double-quote
#     spaces), ref + reflab/mainlab (dashed second .dat in matching colours),
#     one (dashed baseline at y = 1, kept in view; its value is the line's
#     key entry).
#   Key/probe: keypos (inside place, e.g. "top left"; empty = outside right),
#     keyrows (maxrows), keyclear (no opaque bg so empty last-column slots
#     stay clear), keyoffset ("dx,dy" chars), keybox, keyreverse, nokey=1.
#     `probe` writes axis ranges, plot area & char sizes (in GPVAL_TERM
#     units), fonts, keyspacing and canvas width for figures.py place_key().
#   Shared key: keyonly=1 draws only the centred key in `keycols` columns
#     (SHARED_KEYS); bars=1 draws textured swatches (`textures`, barkey.gp),
#     ignoring `dat` (ref only toggles the dashed entry).

if (!exists("keypos")) keypos = ""
if (!exists("keyrows")) keyrows = 0
if (!exists("keyoffset")) keyoffset = ""
if (!exists("nokey")) nokey = 0
if (!exists("keyonly")) keyonly = 0
if (!exists("keycols")) keycols = 0
if (!exists("xlab"))  xlab  = "k"
if (!exists("logx"))  logx  = 0
if (!exists("ylab"))  ylab  = ""
if (!exists("scale")) scale = 1
if (!exists("titles")) titles = names
if (!exists("ref"))   ref   = ""
if (!exists("reflab")) reflab = "reference"
if (!exists("mainlab")) mainlab = ""
if (!exists("logy"))  logy  = 1
if (!exists("one"))   one   = ""

eval(sprintf("set terminal pdfcairo size %s font ',%g'", size, font))
# Drawn twice when logy or one is set: first to /dev/null to inspect yrange.
set output (((logy || one ne "") && !keyonly) ? "/dev/null" : out)
set datafile columnheaders
set grid ytics lc rgb "#e6e6e6"
KEYFONT = sprintf(" font ',%g' spacing %g", keyfont, keyspacing)
if (keypos eq "") { eval("set key outside right top samplen 3" . KEYFONT) } else {
    eval("set key inside " . keypos . " vertical samplen 3" . (exists("keyclear") ? "" : " opaque") . \
         (exists("keybox") ? " box" : "") . (exists("keyreverse") ? " reverse Left" : "") . \
         (keyoffset eq "" ? "" : " offset " . keyoffset) . " maxrows " . \
         (keyrows > 0 ? sprintf("%d", keyrows) : "auto") . KEYFONT)
}
if (nokey) { unset key }
if (logy) { set logscale y }
# A log x axis spans its data (every axis's ends are powers of ten), where
# autoscaling can add an empty decade below (log10 1000 rounds under 3),
# and has its tics at the powers alone: the values an x axis takes (|F|,
# |U|) are powers of ten, so tics between them mark nothing measured.
if (logx) { set logscale x; set autoscale xfix; unset mxtics }
if (exists("xfmt")) { set format x xfmt }
if (exists("xtics")) { eval("set xtics (" . xtics . ")"); set autoscale xfix }
eval(sprintf("set xtics font ',%g'", xticfont))
# The x tics on the bottom border alone, not repeated on the top one, as
# gnuplot does by default; the y tics keep their mirror on the right.
set xtics nomirror
set xlabel xlab
set ylabel ylab

if (keyonly) {
    # The key alone, for figures that share it: the same entries, the
    # reference's or the line at 1's dashed one included, on a canvas with
    # nothing else, the key centred in rows of `keycols` entries.
    unset border; unset tics; unset xlabel; unset ylabel; unset grid; unset logscale
    set margins 0, 0, 0, 0
    set xrange [0:1]; set yrange [0:1]
    if (exists("bars")) {
        # Bar figures' key, as barkey.gp draws theirs: a filled swatch before
        # each title, then the same key again with each swatch's texture
        # from `textures` over it and its text in transparent ink (KEYTEX).
        set style fill solid 1.0 border rgb "white"
        eval("set key center center horizontal reverse Left samplen 2 maxcols " . \
             (keycols > 0 ? sprintf("%d", keycols) : "auto") . KEYFONT)
        set multiplot
        plot for [i=1:words(titles)] NaN with boxes lc rgb word(colors, i) title word(titles, i)
        set key textcolor rgb "#ff000000"
        plot for [i=1:words(titles)] NaN with boxes lc rgb "white" fs transparent pattern int(word(textures, i)) \
                  noborder title word(titles, i)
        unset multiplot
    } else {
    eval("set key center center horizontal samplen 3 maxcols " . \
         (keycols > 0 ? sprintf("%d", keycols) : "auto") . KEYFONT)
    plot for [i=1:words(titles)] NaN with linespoints lw linewidth ps pointsize lc rgb word(colors, i) \
              pt int(word(points, i)) title word(titles, i), \
         NaN with lines lw linewidth lc rgb "#555555" title (ref ne "" ? mainlab : ""), \
         NaN with lines lw 1 dt 2 lc rgb "#555555" title (ref ne "" ? reflab : one)
    }
} else { if (ref eq "" && one ne "") {
    plot for [i=1:words(names)] dat using 1:(column(word(names, i)) * scale) with linespoints \
              lw linewidth ps pointsize lc rgb word(colors, i) pt int(word(points, i)) title word(titles, i), \
         1 with lines lw 1 dt 2 lc rgb "#555555" title one
} else { if (ref eq "") {
    plot for [i=1:words(names)] dat using 1:(column(word(names, i)) * scale) with linespoints \
              lw linewidth ps pointsize lc rgb word(colors, i) pt int(word(points, i)) title word(titles, i)
} else {
    plot for [i=1:words(names)] dat using 1:(column(word(names, i)) * scale) with linespoints \
              lw linewidth ps pointsize lc rgb word(colors, i) pt int(word(points, i)) title word(titles, i), \
         for [i=1:words(names)] ref using 1:(column(word(names, i)) * scale) with lines \
              lw 1 dt 2 lc rgb word(colors, i) notitle, \
         NaN with lines lw linewidth lc rgb "#555555" title mainlab, \
         NaN with lines lw 1 dt 2 lc rgb "#555555" title reflab
} } }

# The line at 1 is in the autoscaled range, at its end when every value is
# on one side of it, where it lies on the border and is hidden: the range
# is then taken a twentieth further past it, so that it shows inside the
# plot. Then the draw.
if (one ne "" && !logy && !keyonly) {
    LO = GPVAL_Y_MIN; HI = GPVAL_Y_MAX; PAD = (HI - LO) / 20
    if (abs(HI - 1) < 1e-9) { HI = 1 + PAD }
    if (abs(LO - 1) < 1e-9) { LO = 1 - PAD }
    set yrange [LO:HI]
    set output out
    replot
}

# A log y axis's major tics at its powers of ten alone, labelled 10^n,
# with minor ones at 2 to 9 times each: on a span of a decade or two gnuplot
# puts major tics at 2, 3, ... times a power as well, which a 10^n label
# would misname, and no tic series is placed reliably over such a span. So
# the first draw's range, as autoscaling made it, is kept and
# its tics set one by one; a power of ten at the range's end within
# rounding is put exactly at the end, where it is not dropped. Then the
# draw.
if (logy && !keyonly) {
    LO = GPVAL_Y_MIN; HI = GPVAL_Y_MAX
    E0 = ceil(log10(LO) - 1e-9); E1 = floor(log10(HI) + 1e-9)
    TIC(e) = abs(e - log10(LO)) < 1e-9 ? LO : (abs(e - log10(HI)) < 1e-9 ? HI : 10.0 ** e)
    set yrange [LO:HI]
    set ytics (sprintf("10^{%d}", E0) TIC(E0))
    do for [e=E0 + 1:E1] { set ytics add (sprintf("10^{%d}", e) TIC(e)) }
    do for [e=E0 - 1:E1] { do for [m=2:9] {
        V = m * 10.0 ** e
        if (V > LO && V < HI) { set ytics add ("" V 1) }
    } }
    set output out
    replot
}

if (exists("probe")) {
    set print probe
    print sprintf("%.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %g %g %g %.17g", \
                  GPVAL_X_MIN, GPVAL_X_MAX, GPVAL_Y_MIN, GPVAL_Y_MAX, \
                  GPVAL_TERM_XMIN, GPVAL_TERM_XMAX, GPVAL_TERM_YMIN, GPVAL_TERM_YMAX, \
                  1.0 * GPVAL_TERM_HCHAR / GPVAL_TERM_SCALE, 1.0 * GPVAL_TERM_VCHAR / GPVAL_TERM_SCALE, \
                  font, keyfont, keyspacing, 1.0 * GPVAL_TERM_XSIZE / GPVAL_TERM_SCALE)
    unset print
}
