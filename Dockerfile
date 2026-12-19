# One file, two images sharing the base and dependency layers:
#   --target lambda    the digest, visual and token-refresh Lambdas (the default, last stage)
#   --target research  the deep-research agent on AgentCore Runtime (ARM64, the Runtime's architecture):
#                      the same set plus the `research` extra, serving the HTTP contract on :8080
# Pinned by digest, so CI (which pulls the same manifest through a mirror: GitHub's shared runners hit
# public.ecr.aws's anonymous pull limit) and the deployed images build on the same base.
ARG BASE_IMAGE=public.ecr.aws/docker/library/python:3.12-slim@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b
FROM ${BASE_IMAGE} AS base
ARG GIT_REVISION=unknown
LABEL org.opencontainers.image.revision=${GIT_REVISION}

WORKDIR /app

# The base is pinned by digest, and its OS packages age between bumps (11 HIGH CVEs on 11-23): take Debian's
# security updates at build time.
RUN apt-get update && apt-get -y upgrade && rm -rf /var/lib/apt/lists/*

# Install the EXACT dependency set uv.lock pins — the same one CI resolves and the test suite
# exercises. `pip install .` re-resolved pyproject's version ranges at build time, so the image
# could ship a dependency set no test had ever run against. Dependencies are installed BEFORE the
# source is copied so a code-only change reuses this layer.
COPY pyproject.toml uv.lock ./
RUN pip install --no-cache-dir --upgrade pip uv==0.13.15 && \
    uv export --frozen --no-dev --no-emit-project -o /tmp/requirements.txt && \
    uv pip install --system --no-cache -r /tmp/requirements.txt && \
    rm /tmp/requirements.txt

# The application source, copied the same way into both images.
FROM scratch AS source
COPY shared/ /app/shared/
COPY domain/ /app/domain/
COPY application/ /app/application/
COPY adapters/ /app/adapters/
COPY entrypoints/ /app/entrypoints/
COPY config/ /app/config/
COPY assets/ /app/assets/

FROM base AS research
# Only what the `research` extra adds on top of the shared set.
RUN uv export --frozen --no-dev --no-emit-project --extra research -o /tmp/requirements.txt && \
    uv pip install --system --no-cache -r /tmp/requirements.txt && \
    rm /tmp/requirements.txt
COPY --from=source /app/ /app/
RUN uv pip install --system --no-cache --no-deps . && rm -rf build omnisummary.egg-info
# Non-root; HOME points at the writable scratch so libraries that cache under ~ do not fail.
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin app
USER 10001
ENV PYTHONUNBUFFERED=1 HOME=/tmp
EXPOSE 8080
CMD ["python", "-m", "entrypoints.research_runtime"]

FROM base AS lambda
COPY --from=source /app/ /app/
# --no-deps: the pinned set above is authoritative; installing the project must not pull anything
# newer. awslambdaric is the Lambda runtime shim, not an application dependency.
RUN uv pip install --system --no-cache --no-deps . && \
    pip install --no-cache-dir awslambdaric==4.0.2 && \
    rm -rf build omnisummary.egg-info

# Run as a non-root user. Lambda honours USER, and nothing here writes inside the image at runtime
# (state goes to S3, scratch to /tmp, which is world-writable in the Lambda sandbox). Added last so
# the pip installs above still run as root.
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin app
USER 10001

ENV PYTHONUNBUFFERED=1

ENTRYPOINT ["python", "-m", "awslambdaric"]
CMD ["entrypoints.digest_handler.handler"]
