#!/bin/sh
# Installs this machine's tenspile package with the distribution's own tool, then checks it: its files, its version,
# and a file made from a very small model. Run as root in a distribution's container, from the repository root:
#
#   packaging/smoke-test.sh <folder with the packages> <the small model's folder>
#
# POSIX sh, as some distributions' images have no bash.
set -eu

dist=$1
model=$2
version=$(sed -n 's/^version = "\(.*\)"$/\1/p' Cargo.toml | head -n 1)

fail() {
    echo "FAILED: $*" >&2
    exit 1
}

case $(uname -m) in
    x86_64) deb_arch=amd64 rpm_arch=x86_64 ;;
    aarch64) deb_arch=arm64 rpm_arch=aarch64 ;;
    *) fail "unknown machine $(uname -m)" ;;
esac

# The paths start with ./ so that apt and dnf install the file instead of searching their repositories. Installing
# also installs the declared dependencies, which checks that each distribution has them under those names.
if command -v apt-get > /dev/null 2>&1; then
    pkg=./$dist/tenspile_${version}-1_${deb_arch}.deb
    [ -f "$pkg" ] || fail "$pkg is missing"
    [ "$(dpkg-deb -f "$pkg" Architecture)" = "$deb_arch" ] || fail "wrong architecture in $pkg"
    listing=$(dpkg -c "$pkg")
    licences="usr/share/doc/tenspile/copyright usr/share/doc/tenspile/THIRD-PARTY-LICENSES.txt"
    apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y "$pkg"
else
    pkg=./$dist/tenspile-${version}-1.${rpm_arch}.rpm
    [ -f "$pkg" ] || fail "$pkg is missing"
    [ "$(rpm -qp --qf '%{ARCH}' "$pkg" 2> /dev/null)" = "$rpm_arch" ] || fail "wrong architecture in $pkg"
    listing=$(rpm -qlp "$pkg" 2> /dev/null)
    licences="usr/share/licenses/tenspile/LICENSE-MIT usr/share/licenses/tenspile/LICENSE-APACHE"
    licences="$licences usr/share/licenses/tenspile/THIRD-PARTY-LICENSES.txt"
    if command -v dnf > /dev/null 2>&1; then
        dnf install -y "$pkg"
    elif command -v zypper > /dev/null 2>&1; then
        # zypper exits 106 when it installed the package but skipped a repository it could not refresh (a mirror
        # caught mid-sync); the package's install is what is checked.
        status=0
        zypper --non-interactive install --allow-unsigned-rpm "$pkg" || status=$?
        case $status in
            0) ;;
            106) rpm -q tenspile > /dev/null || fail "zypper skipped a repository and tenspile is not installed" ;;
            *) fail "zypper exited $status" ;;
        esac
    else
        fail "no apt-get, dnf or zypper here"
    fi
fi

# The package's own list of files, not the disk: some images are set up to leave documentation out when installing.
for file in usr/bin/tenspile usr/share/man/man1/tenspile.1.gz usr/share/doc/tenspile/README.md $licences; do
    case $listing in
        *"$file"*) ;;
        *) fail "$pkg does not hold $file" ;;
    esac
done

expected="tenspile $version"
actual=$(tenspile --version | head -n 1)
[ "$actual" = "$expected" ] || fail "tenspile --version said '$actual', expected '$expected'"

# Real work, not only a version: a GGUF file made from the small model.
tenspile make Q6_K "$model" /tmp/small.gguf || fail "tenspile make failed"
[ "$(head -c 4 /tmp/small.gguf)" = GGUF ] || fail "what tenspile made is no GGUF file"

echo "OK: $pkg"
