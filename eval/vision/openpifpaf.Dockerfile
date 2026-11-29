FROM python:3.10-bookworm
ENV MAX_JOBS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PIP_DEFAULT_TIMEOUT=180
RUN pip install --no-cache-dir "setuptools<70" wheel ninja "numpy<2" "pillow<10" opencv-python-headless==4.10.0.84
RUN pip install --no-cache-dir torch==1.13.1+cpu torchvision==0.14.1+cpu --extra-index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir --no-build-isolation openpifpaf==0.13.11
WORKDIR /work
