# DMI-Lib (ProjectDMX/DMI) on the vLLM release its integration supports exactly (0.27.1), so it
# shares its engine with vllm-plain/0-27-1. Installed as docs/install.md and docs/vllm.md build it:
# the clickhouse-cpp client, DMI and DMI-vLLM-Integration editable with --no-deps (DMI borrows
# vLLM's dependency set, so the image keeps its vLLM and torch), then the native backend and the
# capture extensions, which link libcurl. `make -C native` compiles for the visible GPU by default;
# a build has none, so SM_ARCH names the H100's. DMI persists captures through ClickHouse: the
# static server binary (DMI's measurements run 25.12), started per engine by backend.py.
ARG VLLM_IMAGE=vllm/vllm-openai:v0.27.1
FROM ${VLLM_IMAGE}
ARG DMI_REF=86e937b549315f473be500683eb15a88818d4abc
ARG DMI_VLLM_REF=23717cb0d27d9f696222ec2bc8e808e2f14709f0
ARG CLICKHOUSE_VERSION=25.12.11.4
ARG SM_ARCH=sm_90
RUN apt-get update && apt-get install -y --no-install-recommends \
        git cmake pkg-config libcurl4-openssl-dev curl ca-certificates \
    && curl -fsSL -o /tmp/clickhouse.deb \
        "https://packages.clickhouse.com/deb/pool/main/c/clickhouse/clickhouse-common-static_${CLICKHOUSE_VERSION}_amd64.deb" \
    && apt-get install -y --no-install-recommends /tmp/clickhouse.deb \
    && rm -rf /tmp/clickhouse.deb /var/lib/apt/lists/*
RUN git clone https://github.com/ProjectDMX/DMI.git /opt/dmi \
    && git -C /opt/dmi checkout ${DMI_REF} \
    && git -C /opt/dmi submodule update --init third_party/clickhouse-cpp third_party/vllm-integration \
    && git -C /opt/dmi/third_party/vllm-integration checkout ${DMI_VLLM_REF}
RUN cmake -S /opt/dmi/third_party/clickhouse-cpp -B /opt/dmi/third_party/clickhouse-cpp/build \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
    && cmake --build /opt/dmi/third_party/clickhouse-cpp/build -j
RUN python3 -m pip install --no-cache-dir --no-deps -e /opt/dmi -e /opt/dmi/third_party/vllm-integration \
    && python3 -m pip install --no-cache-dir "clickhouse-driver>=0.2.0" \
    && make -C /opt/dmi/native -j PYTHON=python3 SM_ARCH=${SM_ARCH} \
    && python3 -c "import dmi.api.v1, dmi.configuration" \
    && mkdir -p /models /outputs \
    && chmod 0777 /models /outputs
