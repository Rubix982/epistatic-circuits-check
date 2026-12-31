#!/bin/sh
# The writeup's video, in one command: brings in patternbook's video kit, builds data.js from the results if it isn't
# there (or with --data), films the tall version (1080 x 1350, for a phone's feed) and the wide one (1600 x 1000, for
# the README), checks each with patternbook's video/make.mjs (which prints what to fix), and writes each version's
# poster frame: the card image (wide, 1200 x 750) and the post image (tall). The wide film is also written smaller, as
# readme.mp4, because GitHub plays a video in a README only if it was uploaded there, and uploads stop at 10 MB.
#   writeup/video/make.sh /path/to/patternbook [tall|wide|both|storyboard|check] [--data]
# storyboard: no film, a still at the end of every beat in both sizes (out/storyboard/<size>/), in a few seconds: look
# at it before filming. check: every text and story check in both sizes without filming (out/check/<size>/report.md),
# in about a minute each: film only once it passes.
# Needs patternbook (github.com/Rubix982/patternbook) with node, ffmpeg and its headless Chrome, and this project's .venv
# for the data. Writes writeup/video/out/<size>/ (video.mp4, report.md, poster.png), out/wide/readme.mp4 and out/card.jpg.
set -eu
pb=${1:?"give the path to patternbook"}; which=${2:-both}
cd "$(dirname "$0")/../.."
v=writeup/video
# the kit's helpers, as the page loads them (committed beside it, so the page also opens on its own)
for f in timeline.js strip.js scene3d.js; do
  { echo "// Copied from patternbook (github.com/Rubix982/patternbook, video/lib/$f) by make.sh."; cat "$pb/video/lib/$f"; } > "$v/$f"
done
cp "$pb/video/lib/vendor/three.js" "$pb/video/lib/vendor/three.LICENSE" "$v/"   # three.js, bundled as one script (MIT)
case " $* " in *" --data "*) rm -f "$v/data.js" ;; esac
# The video's length follows from its captions' reading time; this range only catches a runaway (2026-12-31: the
# writing pass added a title sentence and split three beats, 201 s -> 229 s).
SECS=180-240
[ -f "$v/data.js" ] || .venv/bin/python "$v/data.py"
if [ "$which" = check ]; then
  node "$pb/video/make.mjs" "$v/index.html" --size 1080x1350 --shown 390 --secs "$SECS" --out "$v/out/check/1080x1350" --text
  node "$pb/video/make.mjs" "$v/index.html" --size 1600x1000 --shown 830 --secs "$SECS" --out "$v/out/check/1600x1000" --text
  exit 0
fi
if [ "$which" = storyboard ]; then
  for size in 1080x1350 1600x1000; do node "$pb/video/storyboard.mjs" "$v/index.html" --size $size --out "$v/out/storyboard/$size"; done
  exit 0
fi
film() {   # film <name> <size> <width it is shown at: 390 for a phone, 830 for a README on a desktop>
  node "$pb/video/make.mjs" "$v/index.html" --size "$2" --shown "$3" --secs "$SECS" --out "$v/out/$1"
  node "$pb/video/render.mjs" "$v/index.html" --size "$2" --stills poster --out "$v/out/$1/poster.mp4" >/dev/null
  mv "$v/out/$1/stills/poster.png" "$v/out/$1/poster.png" && rmdir "$v/out/$1/stills"
}
[ "$which" = wide ] || film tall 1080x1350 390
if [ "$which" != tall ]; then
  film wide 1600x1000 830
  ffmpeg -y -loglevel error -i "$v/out/wide/poster.png" -vf scale=1200:750:flags=lanczos -q:v 3 "$v/out/card.jpg"
  for crf in 24 27 30 33; do   # the best quality under the limit, at 1280 wide (smaller, so it needs less squeezing)
    ffmpeg -y -loglevel error -i "$v/out/wide/video.mp4" -vf scale=1280:-2:flags=lanczos -c:v libx264 -preset slow -crf $crf -pix_fmt yuv420p \
      -movflags +faststart -an "$v/out/wide/readme.mp4"
    size=$(wc -c < "$v/out/wide/readme.mp4"); [ "$size" -lt 10000000 ] && break
  done
  [ "$size" -lt 10000000 ] || { echo "readme.mp4 is $size bytes even at -crf 33, over GitHub's 10 MB upload limit"; exit 1; }
  echo "readme.mp4: $size bytes at -crf $crf"
fi
ls -l "$v"/out/*/video.mp4 "$v"/out/wide/readme.mp4 "$v"/out/*/poster.png 2>/dev/null
