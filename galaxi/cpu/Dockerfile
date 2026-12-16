# galaxi, CPU build -- the environment that identifies and quantifies the
# minerals in one powder pattern, matched to the versions that produced the
# lab's evaluated results on Compute2.
#
# The `galaxi` image beside this one is the training environment: CUDA, torch
# 2.5.1, no R. Sample analysis needs a different set: GALAXI's detectors at
# the torch version they were trained and evaluated with, Dara's refinement
# with its BGMN engine, and R with powdR for full pattern summation. powdR
# consumes the phases refinement keeps, in the same run, so it is a dependency
# of this inference step rather than a second model.
#
# Every version comes from the Compute2 record (requirements.txt and
# r-packages.txt, copied here) and the build fails if what is installed
# differs from it. The one intended difference is the CPU build of torch;
# whether it gives the same answers as the CUDA build on CPU nodes is checked
# by running a pattern whose Compute2 result is known, not assumed.
#
# The image holds software only. The detector weights (82 detectors, 23 GB),
# their reference structures and the analysis scripts are mounted at run time.

FROM rocker/r-ver:4.5.2

ENV DEBIAN_FRONTEND=noninteractive \
    TZ=UTC \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONNOUSERSITE=1 \
    MPLBACKEND=Agg \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH

# Compilers and headers for the R packages built from source and for Dara,
# which installs from a git commit rather than a wheel.
RUN apt-get update && apt-get install -y --no-install-recommends \
        git ca-certificates curl unzip build-essential cmake pkg-config \
        libcurl4-openssl-dev libssl-dev libxml2-dev libpng-dev \
        libfontconfig1-dev libfreetype6-dev libharfbuzz-dev libfribidi-dev \
        libjpeg-dev libtiff-dev zlib1g-dev libuv1-dev \
    && rm -rf /var/lib/apt/lists/*

# ---- R: powdR 1.3.0 and its imports -------------------------------------
# The route the Compute2 library was installed by: the imports from a dated
# CRAN snapshot, then powdR from its archived source, which has left active
# CRAN. R ships older copies of seven recommended packages; the library has
# the snapshot's, so those are installed first and the rest build on them.
ARG CRAN_SNAPSHOT=https://packagemanager.posit.co/cran/2026-09-30
ARG POWDR_SHA256=7c691e45c28ef12626f908123b3b5031eeedadf81edb096f7cff19d2fa207dae
RUN curl -fsSL -o /tmp/powdR_1.3.0.tar.gz \
        https://cran.r-project.org/src/contrib/Archive/powdR/powdR_1.3.0.tar.gz \
    && echo "${POWDR_SHA256}  /tmp/powdR_1.3.0.tar.gz" | sha256sum -c - \
    && Rscript -e "options(repos = c(CRAN = '${CRAN_SNAPSHOT}'), Ncpus = parallel::detectCores()); \
        install.packages(c('lattice', 'MASS', 'Matrix', 'mgcv', 'nlme', 'nnet', 'survival')); \
        install.packages(c('plyr', 'reshape', 'plotly', 'ggplot2', 'ggpubr', 'shiny', 'DT', \
                           'nnls', 'shinyWidgets', 'baseline', 'tidyr', 'FactoMineR', \
                           'factoextra', 'rxylib', 'jsonlite')); \
        install.packages('/tmp/powdR_1.3.0.tar.gz', repos = NULL, type = 'source'); \
        library(powdR)" \
    && rm /tmp/powdR_1.3.0.tar.gz

# ---- Python 3.11.14 and the frozen package set --------------------------
# --no-deps installs exactly the frozen set; `uv pip check` then confirms it
# is consistent. The CPU torch wheel is on PyTorch's own index.
COPY --from=ghcr.io/astral-sh/uv:0.13.15 /uv /usr/local/bin/uv
COPY requirements.txt r-packages.txt /opt/galaxi-env/
RUN uv python install 3.11.14 \
    && uv venv /opt/venv --python 3.11.14 \
    && uv pip install --no-deps \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        --index-strategy unsafe-best-match \
        -r /opt/galaxi-env/requirements.txt \
    && uv pip check

# ---- BGMN, Dara's refinement engine -------------------------------------
# Dara fetches BGMN on first use from an unversioned URL. Fetched at build
# instead, so a job needs no network, and checked against the binary that
# ran on Compute2.
ARG BGMN_ZIP_SHA256=d0f94224a9d422a7fdd13e8d29626e3e6df6ec0700aefe614414aabede7c1869
ARG BGMN_SHA256=10cc9c1de0cca0eb6e12ff20abd44e959489c7d87082463639cfd297cfe9d23f
RUN BGMN_DIR="$(python -c 'import dara, os; print(os.path.join(os.path.dirname(dara.__file__), "bgmn"))')" \
    && curl -fsSL -o /tmp/bgmn.zip https://www.ocf.berkeley.edu/~yuxingfei/bgmn/bgmnwin_Linux.zip \
    && echo "${BGMN_ZIP_SHA256}  /tmp/bgmn.zip" | sha256sum -c - \
    && unzip -q /tmp/bgmn.zip -d "$BGMN_DIR" \
    && rm /tmp/bgmn.zip \
    && chmod +x "$BGMN_DIR"/BGMNwin/bgmn "$BGMN_DIR"/BGMNwin/teil \
                "$BGMN_DIR"/BGMNwin/eflech "$BGMN_DIR"/BGMNwin/output \
    && echo "${BGMN_SHA256}  $BGMN_DIR/BGMNwin/bgmn" | sha256sum -c -

# ---- Build smoke test: offline, no weights ------------------------------
# Every Python and R package matches the Compute2 record (torch apart from its
# build tag), torch is the CPU build, and the stack reaches each tool the run
# uses.
RUN python - <<'EOF'
import importlib.metadata as im
import re

want = {}
for line in open("/opt/galaxi-env/requirements.txt"):
    line = line.strip()
    m = re.match(r"^([A-Za-z0-9_.-]+)==(\S+)$", line)
    if m:
        want[m.group(1)] = m.group(2)
bad = [(n, v, im.version(n)) for n, v in want.items() if im.version(n) != v]
assert not bad, f"Python versions differ from the record: {bad}"

import torch
assert torch.version.cuda is None, "a CUDA torch was installed"
import galaxi  # noqa: F401
from galaxi.evaluation.model_evaluator import ModelEvaluator  # noqa: F401
from dara.bgmn_worker import BGMNWorker
BGMNWorker()  # finds the binary instead of downloading it
for p in ("galaxi", "dara-xrd", "torch", "pymatgen", "ray"):
    print(p, im.version(p))
print("python packages match the record:", len(want))
EOF
RUN Rscript -e "rec <- read.table('/opt/galaxi-env/r-packages.txt', col.names = c('pkg', 'ver'), colClasses = 'character'); \
    have <- installed.packages()[, 'Version']; \
    bad <- rec[is.na(have[rec\$pkg]) | have[rec\$pkg] != rec\$ver, ]; \
    if (nrow(bad)) { print(cbind(bad, installed = have[bad\$pkg])); stop('R packages differ from the record') }; \
    library(powdR); cat('R', as.character(getRversion()), '| powdR', as.character(packageVersion('powdR')), '| R packages match the record:', nrow(rec), '\n')"

LABEL org.opencontainers.image.title="galaxi (CPU)" \
      org.opencontainers.image.description="GALAXI detection, Dara refinement with BGMN, and powdR full pattern summation, on CPU, pinned to the versions of the lab's evaluated Compute2 environment. Software only; detector weights, reference structures and analysis scripts are mounted at run time" \
      org.opencontainers.image.source="https://github.com/bradleylab/ml-containers" \
      org.opencontainers.image.documentation="https://github.com/bradleylab/ml-containers/blob/main/galaxi/cpu/README.md" \
      org.opencontainers.image.version="v2-cpu" \
      org.opencontainers.image.vendor="bradleylab" \
      bradleylab.model.upstream="https://github.com/Szymanski-Group/galaxi" \
      bradleylab.model.paper="https://arxiv.org/abs/2609.06908" \
      bradleylab.model.task="powder XRD: identify phases with per-phase detectors, refine, quantify by full pattern summation" \
      bradleylab.model.gpu="none" \
      bradleylab.model.status="experimental"

WORKDIR /work
CMD ["python", "-c", "print('galaxi CPU ready: mount detectors, references and scripts, then run the analysis')"]
