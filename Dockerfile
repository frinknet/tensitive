# ---------------------------------------------------------------------------
# Stage A: Aquire toybox, SSL certs, tzdata. No source dependency.
# ---------------------------------------------------------------------------
FROM caddy:2.11.9-builder-alpine AS build

RUN apk add --no-cache ca-certificates tzdata curl

ARG TARGETARCH
RUN case "${TARGETARCH}" in \
      "amd64") TOYBOX_ARCH="x86_64" ;; \
      "arm64") TOYBOX_ARCH="aarch64" ;; \
      *) echo "Unsupported arch: ${TARGETARCH}" && exit 1 ;; \
    esac \
    && mkdir -p /out/licenses/toybox \
    && curl -fsSL "https://codeberg.org/landley/toybox/raw/branch/master/LICENSE" -o /out/licenses/toybox/LICENSE \
    && curl -fsSL "https://landley.net/toybox/bin/toybox-${TOYBOX_ARCH}" -o /out/toybox \
    && chmod +x /out/toybox

# ---------------------------------------------------------------------------
# Stage B: Build echowitz binary. Pure Go, no CGo, no external binaries.
# ---------------------------------------------------------------------------
WORKDIR /src

# cache the module downloads separately from the source
COPY go.mod go.sum ./
RUN --mount=type=cache,id=gomod,target=/go/pkg/mod \
    go mod download

COPY . .

RUN --mount=type=cache,id=gomod,target=/go/pkg/mod \
    --mount=type=cache,id=gobuild,target=/root/.cache/go-build \
    CGO_ENABLED=0 GOOS=linux \
    go build -buildvcs=false -trimpath -o /out/echowitz ./cmd/echowitz

# record the binary version for image verification
RUN go version -m /out/echowitz > /out/versions.txt

# collect the license of echowitz itself
RUN --mount=type=cache,id=gomod,target=/go/pkg/mod \
    mkdir -p /out/licenses/echowitz \
    && cp LICENSE /out/licenses/echowitz/

# ---------------------------------------------------------------------------
# Stage C: Compose scratch image
# ---------------------------------------------------------------------------
FROM scratch

COPY --from=build /out/licenses            /usr/share/licenses
COPY --from=build /out/versions.txt        /usr/share/licenses/versions.txt
COPY --from=build /etc/ssl/certs           /etc/ssl/certs
COPY --from=build /usr/share/zoneinfo      /usr/share/zoneinfo
COPY --from=build /out/echowitz            /bin/echowitz
COPY --from=build /out/toybox              /bin/toybox

# populate toybox
RUN ["/bin/toybox", "sh", "-c", "cd /bin && for i in $(./toybox); do if [ \"$i\" != toybox ]; then ./toybox ln -s toybox \"$i\"; fi; done && test -L /bin/sh && test -L /bin/ls"]
RUN mkdir -p /etc/caddy /var/lib/caddy /var/cache/caddy /tmp && chmod 1777 /tmp

ENV PATH="/bin:/usr/bin:/usr/local/bin"
ENV XDG_CONFIG_HOME="/etc/caddy"
ENV XDG_DATA_HOME="/var/lib/caddy"
ENV XDG_CACHE_HOME="/var/cache/caddy"
ENV TMPDIR="/tmp"
ENV HOME="/tmp"

EXPOSE 80 443 443/udp

WORKDIR /srv/www
ENTRYPOINT ["/bin/echowitz"]
