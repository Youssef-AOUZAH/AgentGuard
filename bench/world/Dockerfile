# The sandbox image for world-model episodes (bench/world/). Commands run here only, as `nobody`,
# with no network, a read-only root and every capability dropped (see bench/world/sandbox.py).
# Ubuntu rather than Debian only because its mirrors are the ones our build machines can reach.
FROM ubuntu:24.04
RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      python3 strace make curl wget perl procps cron ca-certificates file less \
 && rm -rf /var/lib/apt/lists/*
COPY driver.py /opt/world/driver.py
