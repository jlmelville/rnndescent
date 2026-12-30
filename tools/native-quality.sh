#!/usr/bin/env bash

set -euo pipefail

usage() {
  printf 'Usage: %s\n' "${0##*/}"
}

case "${1-}" in
  "")
    ;;
  -h|--help)
    usage
    exit 0
    ;;
  *)
    printf '%s: unexpected argument: %s\n' "${0##*/}" "$1" >&2
    usage >&2
    exit 2
    ;;
esac

script_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
repo_root=$(CDPATH='' cd -- "$script_dir/.." && pwd)
cd "$repo_root"

required_commands=(Rscript g++ clang++ clang-format find mktemp sort)
for required_command in "${required_commands[@]}"; do
  if ! command -v "$required_command" >/dev/null 2>&1; then
    printf '%s: required command not found: %s\n' \
      "${0##*/}" "$required_command" >&2
    exit 1
  fi
done

required_formatter_version=21.1.8
formatter_version_output=$(clang-format --version)
if [[ $formatter_version_output =~ clang-format\ version\ ([0-9]+\.[0-9]+\.[0-9]+) ]]; then
  formatter_version=${BASH_REMATCH[1]}
else
  printf '%s: unable to determine clang-format version from: %s\n' \
    "${0##*/}" "$formatter_version_output" >&2
  exit 1
fi
if [[ $formatter_version != "$required_formatter_version" ]]; then
  printf '%s: clang-format %s is required, found %s\n' \
    "${0##*/}" "$required_formatter_version" "$formatter_version" >&2
  exit 1
fi

r_include=$(Rscript --vanilla -e 'cat(R.home("include"))')
if [[ ! -d $r_include ]]; then
  printf '%s: R include directory not found: %s\n' \
    "${0##*/}" "$r_include" >&2
  exit 1
fi

linking_to_packages=()
while IFS= read -r linking_to_package; do
  linking_to_packages+=("$linking_to_package")
done < <(
  Rscript --vanilla -e '
    description <- read.dcf("DESCRIPTION")
    packages <- trimws(strsplit(description[1L, "LinkingTo"], ",")[[1L]])
    cat(packages, sep = "\n")
  '
)
if ((${#linking_to_packages[@]} == 0)); then
  printf '%s: DESCRIPTION does not declare any LinkingTo packages\n' \
    "${0##*/}" >&2
  exit 1
fi

dependency_include_flags=()
for linking_to_package in "${linking_to_packages[@]}"; do
  package_include=$(
    Rscript --vanilla -e '
      package <- commandArgs(trailingOnly = TRUE)[[1L]]
      cat(system.file("include", package = package))
    ' "$linking_to_package"
  )
  if [[ ! -d $package_include ]]; then
    printf '%s: include directory unavailable for LinkingTo package %s\n' \
      "${0##*/}" "$linking_to_package" >&2
    exit 1
  fi
  dependency_include_flags+=(-isystem "$package_include")
done

scratch_dir=$(mktemp -d "${TMPDIR:-/tmp}/rnndescent-native-quality.XXXXXX")
cleanup() {
  rm -rf -- "$scratch_dir"
}
trap cleanup EXIT HUP INT TERM

common_flags=(
  -pthread
  -fPIC
  -DSTRICT_R_HEADERS
  -DRCPP_NO_MODULES
  -Isrc
  -Iinst/include
  -isystem "$r_include"
  "${dependency_include_flags[@]}"
  -Wall
  -Wextra
  -Wpedantic
  -Wformat=2
  -Wnull-dereference
  -Werror
  -fsyntax-only
)
compilers=(g++ clang++)
cxx11_headers=(pforr.h)
cxx17_headers=(rnndescent/random.h)
for header_file in inst/include/tdoann/*.h; do
  cxx17_headers+=("${header_file#inst/include/}")
done
maintained_sources=(
  src/rnn_bruteforce.cpp
  src/rnn_hub.cpp
  src/rnn_indextograph.cpp
  src/rnn_kdtree.cpp
  src/rnn_merge.cpp
  src/rnn_nnd.cpp
  src/rnn_prepare.cpp
  src/rnn_prepared_index.cpp
  src/rnn_randnbrs.cpp
  src/rnn_rptree.cpp
  src/rnn_search.cpp
  src/rnn_util.cpp
)

probe_headers() {
  local language_standard=$1
  shift
  local header_file
  local compiler
  local probe_source

  for header_file in "$@"; do
    probe_source="$scratch_dir/${header_file//\//-}.cpp"
    cat >"$probe_source" <<EOF
#include <$header_file>

int main() { return 0; }
EOF
    for compiler in "${compilers[@]}"; do
      if [[ $compiler == clang++ ]]; then
        "$compiler" -stdlib=libc++ "-std=$language_standard" \
          "${common_flags[@]}" "$probe_source"
      else
        "$compiler" "-std=$language_standard" "${common_flags[@]}" \
          "$probe_source"
      fi
    done
  done
}

probe_headers c++11 "${cxx11_headers[@]}"
probe_headers gnu++17 "${cxx17_headers[@]}"

for compiler in "${compilers[@]}"; do
  for source_file in "${maintained_sources[@]}"; do
    if [[ $compiler == clang++ ]]; then
      "$compiler" -stdlib=libc++ -std=gnu++17 "${common_flags[@]}" \
        "$source_file"
    else
      "$compiler" -std=gnu++17 "${common_flags[@]}" "$source_file"
    fi
  done
done

format_sources=()
while IFS= read -r source_file; do
  format_sources+=("$source_file")
done < <(
  find src inst/include tools -type f \
    \( -name '*.cpp' -o -name '*.h' \) \
    ! -path 'src/RcppExports.cpp' -print | sort
)
clang-format --dry-run --Werror "${format_sources[@]}"

native_test_flags=(-std=gnu++17 -pthread -Isrc -Iinst/include -Wall -Wextra -Wpedantic -Werror)
for compiler in "${compilers[@]}"; do
  compiler_test_flags=("${native_test_flags[@]}")
  if [[ $compiler == clang++ ]]; then
    compiler_test_flags+=(-stdlib=libc++)
  fi
  for native_test in nngraph nnd-route rptree tauprng; do
    test_executable="$scratch_dir/test-$native_test-$compiler"
    "$compiler" "${compiler_test_flags[@]}" "tools/test-$native_test.cpp" -o "$test_executable"
    "$test_executable"
  done
done

tau_ubsan_executable="$scratch_dir/test-tauprng-ubsan"
g++ "${native_test_flags[@]}" -fsanitize=undefined -fno-sanitize-recover=all \
  tools/test-tauprng.cpp -o "$tau_ubsan_executable"
"$tau_ubsan_executable"
printf 'tau_prng UBSan: PASS (GCC)\n'

tools/test-pforr-exception-transport.sh
Rscript --vanilla tools/test-rnn-progress.R

printf 'native-quality: PASS (headers, TUs and format with GCC and Clang/libc++)\n'
