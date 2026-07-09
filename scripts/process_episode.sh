#!/bin/bash
# 에피소드 하나를 통째로 처리: 리먹싱 + 자막 추출 + 정렬 + sentences.json
# 사용법: ./process_episode.sh <영상.mkv> <스크립트.pdf> "<제목>" <출력폴더>
# 예:     ./process_episode.sh ~/…/S01E02.mkv ~/…/오피스2화.pdf "The Office S01E02" ../output/e02
set -euo pipefail

MKV="$1"; PDF="$2"; TITLE="$3"; OUT="$4"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

mkdir -p "$OUT"

echo "== 1/3 영상 확인·리먹싱 =="
codecs=$(ffprobe -v error -show_entries stream=codec_name -of csv=p=0 "$MKV" | tr '\n' ' ')
echo "   스트림: $codecs"
if [[ "$codecs" == *h264* && "$codecs" == *aac* ]]; then
  ffmpeg -y -v error -i "$MKV" -map 0:v:0 -map 0:a:0 -c copy -movflags +faststart "$OUT/video.mp4"
else
  echo "   H.264/AAC가 아니므로 재인코딩합니다 (시간이 걸립니다)"
  ffmpeg -y -v error -i "$MKV" -map 0:v:0 -map 0:a:0 \
    -c:v libx264 -preset fast -crf 22 -c:a aac -movflags +faststart "$OUT/video.mp4"
fi

echo "== 2/3 자막 추출 =="
ffmpeg -y -v error -i "$MKV" -map 0:s:0 "$OUT/subs.srt"

echo "== 3/3 정렬·생성 =="
python3 "$SCRIPT_DIR/preprocess.py" --srt "$OUT/subs.srt" --pdf "$PDF" \
  --title "$TITLE" --out "$OUT/sentences.json"

echo
echo "완료: $OUT/video.mp4 + $OUT/sentences.json"
