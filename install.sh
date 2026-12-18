#!/usr/bin/env bash
# Install every theme in this repo into the Omarchy user themes folder.
# Usage: curl -fsSL https://raw.githubusercontent.com/croahs/ped-omarchy-themes/main/install.sh | bash
set -euo pipefail

repo="${PED_THEMES_REPO:-https://github.com/croahs/ped-omarchy-themes.git}"
omarchy_dir="${XDG_CONFIG_HOME:-$HOME/.config}/omarchy"
themes_dir="$omarchy_dir/themes"

die() { echo "Error: $*" >&2; exit 1; }

command -v git >/dev/null 2>&1 || die "git is not installed."
[[ -d $omarchy_dir ]] || die "$omarchy_dir does not exist. Is Omarchy installed?"

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

git clone --quiet --depth 1 -- "$repo" "$tmp/repo" || die "could not clone $repo"

mkdir -p "$themes_dir"
installed=()
for src in "$tmp/repo/themes"/*/; do
  name="$(basename "$src")"
  rm -rf "${themes_dir:?}/$name"
  cp -r "$src" "$themes_dir/$name"
  installed+=("$name")
done

(( ${#installed[@]} > 0 )) || die "no themes found in $repo"

echo "Installed ${#installed[@]} themes into $themes_dir:"
printf '  %s\n' "${installed[@]}"
echo "Pick one with: omarchy theme set <name>"
