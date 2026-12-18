FROM docker.io/rocm/dev-ubuntu-24.04:7.14.1-full

ENV DEBIAN_FRONTEND=noninteractive
ENV PIP_NO_CACHE_DIR=true

# ---- OS packages --------------
RUN apt-get update && apt-get install -q -y --no-install-recommends \
        build-essential \
        git \
        ca-certificates patch \
        python3-dev \
        python3-venv \
        python3-pip \
        pkg-config \
        zlib1g-dev \
        libtbb-dev \
        libdw1t64 \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get autoremove --yes \
    && apt-get clean

# ---- isolated Python environment --------------------------------------------
RUN git clone https://github.com/SarahBeecroft/BindCraft2.git /app/bindcraft2
#RUN git clone --branch v1.0.4 --depth 1 https://github.com/PacesaLab/BindCraft2.git /app/bindcraft2
WORKDIR /app/bindcraft2
ENV UV_NO_CACHE=1 \
    UV_LINK_MODE=copy \
    VIRTUAL_ENV=/opt/bindcraft2-venv
RUN python3 -m venv ${VIRTUAL_ENV}
ENV PATH="${VIRTUAL_ENV}/bin:${PATH}"
RUN pip install --upgrade uv && \
    uv pip install --python "${VIRTUAL_ENV}/bin/python" --upgrade "jax[rocm7-local]==0.11.0" && \
    uv pip install --python "${VIRTUAL_ENV}/bin/python" -e ".[rocm]"

ENV BINDCRAFT_AF2_PARAMS=/data/references/alphafold_feb2024/databases/params/
ENV XDG_CACHE_HOME=/tmp/.cache
