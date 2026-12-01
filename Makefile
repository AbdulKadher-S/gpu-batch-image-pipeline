NVCC := nvcc
CXXFLAGS := -std=c++17 -O2 -arch=sm_75
LIBS := -lnppc -lnppif -lnppisu

all: pipeline

pipeline: src/main.cu
	$(NVCC) $(CXXFLAGS) $< -o $@ $(LIBS)

run: pipeline
	./pipeline --input data/input --output data/output --max-images 200

clean:
	rm -f pipeline
