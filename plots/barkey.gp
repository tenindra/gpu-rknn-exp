# Bar-figure key: horizontal above the plot (swatch first) or inside via
# `keypos` (KEY_OVERRIDES: `keyrows`, `keyoffset`, `keybox`, matching
# lines.gp). Load after setting KEYFONT, N (names) and XTICS.
#
# `titles` is one key entry per name (double-quote titles with spaces), and
# `textures` a gnuplot fill pattern per name, TEX(i), drawn in white over its
# bars. Because gnuplot draws one fill per key swatch, scripts overlay the
# key's textures via multiplot with identical layout: every text in
# transparent ink, no border, grid, label or arrow, and the x tics from
# XTICS, the script's clause that writes them ("" if it sets them itself),
# since the layout depends on them:
#   set output out; set multiplot; replot; @KEYTEX; unset multiplot
TEX(i) = int(word(textures, i))
INVISIBLE = "'#ff000000'"   # gnuplot's #AARRGGBB, ff the alpha that hides
KEYTEX = exists("nokey") ? "" : "unset border; unset grid; unset label; unset arrow; set tics scale 0; " . \
    "set key noopaque textcolor rgb " . INVISIBLE . "; set tics textcolor rgb " . INVISIBLE . "; " . \
    "set xlabel textcolor rgb " . INVISIBLE . "; set ylabel textcolor rgb " . INVISIBLE . "; " . \
    "plot for [i=1:N] NaN with boxes lc rgb 'white' fs transparent pattern TEX(i) noborder title word(titles, i)" . \
    (XTICS eq "" ? "" : ", " . XTICS)
if (!exists("keypos")) keypos = ""
if (!exists("keyrows")) keyrows = 0
if (!exists("keyoffset")) keyoffset = ""
# nokey=1: no key, which SHARED_KEYS draws once for the figures it groups.
if (exists("nokey")) {
    unset key
} else { if (keypos eq "") {
    set key above horizontal reverse Left samplen 2 font KEYFONT
} else {
    eval("set key inside " . keypos . " vertical reverse Left samplen 2 opaque" . (exists("keybox") ? " box" : "") . \
         " maxrows " . sprintf("%d", keyrows) . \
         (keyoffset eq "" ? "" : " offset " . keyoffset) . " font '" . KEYFONT . "'")
} }
