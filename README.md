# GPU Batch Image Pipeline

[Write 2-3 sentences: what the project does.]

## Requirements
- NVIDIA GPU with CUDA toolkit (tested on Google Colab T4)
- NPP libraries (included with the CUDA toolkit)
- stb_image headers (downloaded into third_party/)

## Build and run
    wget -P third_party https://raw.githubusercontent.com/nothings/stb/master/stb_image.h
    wget -P third_party https://raw.githubusercontent.com/nothings/stb/master/stb_image_write.h
    bash scripts/download_data.sh 200
    make
    ./pipeline --input data/input --output data/output --max-images 200

## Command-line flags
- `--input DIR`: folder of input images (default data/input)
- `--output DIR`: folder for results (default data/output)
- `--max-images N`: maximum number of images to process
- `--no-blur`: skip the Gaussian blur step
- `--help`: show usage

## Sample log
[Paste 4-5 lines from logs/run.log here.]

## Dataset
Images from picsum.photos (random photos, mostly from Unsplash). [Check and state the licence.]
