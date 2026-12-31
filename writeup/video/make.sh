#!/bin/sh
# The writeup's video, in one command: brings in patternbook's video kit, builds data.js from the results if it isn't
# there (or with --data), films the tall version (1080 x 1350, for a phone's feed) and the wide one (1600 x 1000, for
# the README), checks each with patternbook's video/make.mjs (which prints what to fix), and writes each version's
# poster frame: the card image (wide, 1200 x 750) and the post image (tall).
#   writeup/video/make.sh /path/to/patternbook [tall|wide|both] [--data]
# Needs patternbook (github.com/Rubix982/patternbook) with node, ffmpeg and its headless Chrome, and this project's .venv
# for the data. Writes writeup/video/out/<size>/ (video.mp4, report.md, poster.png) and out/card.jpg.
set -eu
pb=${1:?"give the path to patternbook"}; which=${2:-both}
cd "$(dirname "$0")/../.."
v=writeup/video
# the kit's helpers, as the page loads them (committed beside it, so the page also opens on its own)
for f in timeline.js strip.js; do
  { echo "// Copied from patternbook (github.com/Rubix982/patternbook, video/lib/$f) by make.sh."; cat "$pb/video/lib/$f"; } > "$v/$f"
done
case " $* " in *" --data "*) rm -f "$v/data.js" ;; esac
[ -f "$v/data.js" ] || .venv/bin/python "$v/data.py"
film() {   # film <name> <size> <width it is shown at: 390 for a phone, 830 for a README on a desktop>
  node "$pb/video/make.mjs" "$v/index.html" --size "$2" --shown "$3" --secs 60-95 --out "$v/out/$1"
  node "$pb/video/render.mjs" "$v/index.html" --size "$2" --stills poster --out "$v/out/$1/poster.mp4" >/dev/null
  mv "$v/out/$1/stills/poster.png" "$v/out/$1/poster.png" && rmdir "$v/out/$1/stills"
}
[ "$which" = wide ] || film tall 1080x1350 390
if [ "$which" != tall ]; then
  film wide 1600x1000 830
  ffmpeg -y -loglevel error -i "$v/out/wide/poster.png" -vf scale=1200:750:flags=lanczos -q:v 3 "$v/out/card.jpg"
fi
ls -l "$v"/out/*/video.mp4 "$v"/out/*/poster.png 2>/dev/null
