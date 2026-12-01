# GPU Batch Image Pipeline

This project processes a large batch of images on the GPU. Each image is loaded and converted to grayscale, smoothed with an NPP Gaussian blur, and then passed through a custom CUDA Sobel kernel that detects edges. The results are saved as PNG files. It was run on 248 images on a Google Colab Tesla T4.

## Requirements

- NVIDIA GPU with CUDA toolkit (tested on Google Colab T4, `-arch=sm_75`)
- NPP libraries (included with the CUDA toolkit)
- stb_image and stb_image_write headers (downloaded into `third_party/`)

## Project layout

```
src/main.cu               CUDA/C++ source (NPP blur + Sobel kernel)
scripts/download_data.sh  Downloads the sample images
Makefile                  Build and run targets
data/input/               Input images (not committed)
data/output/              Edge-detected output images
logs/                     Run log and before/after comparison
```

## Build and run

```
wget -P third_party https://raw.githubusercontent.com/nothings/stb/master/stb_image.h
wget -P third_party https://raw.githubusercontent.com/nothings/stb/master/stb_image_write.h
bash scripts/download_data.sh 250
make
./pipeline --input data/input --output data/output --max-images 250
```

`make run` builds the program and runs it with the default paths.

## Command-line flags

- `--input DIR`: folder of input images (default `data/input`)
- `--output DIR`: folder for results (default `data/output`)
- `--max-images N`: maximum number of images to process
- `--no-blur`: skip the Gaussian blur step
- `--help`: show usage

## Sample log (Tesla T4)

```
GPU: Tesla T4
Processed 25
Processed 50
Processed 75
Processed 100
Processed 125
Processed 150
Processed 175
Processed 200
Processed 225
Done: 248 images in 7268.63 ms (29.309 ms/image)
```

Of the 250 images downloaded, 248 were processed. Two files could not be decoded by stb_image and were skipped.

## Notes

- Newer CUDA versions removed the old NPP entry points, so the code calls `nppiFilterGaussBorder_8u_C1R_Ctx` and builds the `NppStreamContext` by hand from CUDA device attributes.
- Per-image time is dominated by file I/O and per-image GPU allocation. Possible improvements: reuse device buffers, use CUDA streams, and batch the work.

## Dataset

Images come from [Picsum Photos](https://picsum.photos), which serves photos sourced from Unsplash. See the Picsum website and the Unsplash License for usage terms.
