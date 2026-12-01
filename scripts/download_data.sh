#!/bin/bash
# Downloads N random 512x512 images from picsum.photos.
N=${1:-200}
mkdir -p data/input
for i in $(seq 1 "$N"); do
  curl -sL "https://picsum.photos/seed/$i/512/512.jpg" -o "data/input/img_$i.jpg"
done
echo "Downloaded $N images."
