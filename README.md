# ped-omarchy-themes

A set of themes for [Omarchy](https://omarchy.org): colours, icons, shell and Hyprland settings, and backgrounds.

## Install

```sh
curl -fsSL https://raw.githubusercontent.com/croahs/ped-omarchy-themes/main/install.sh | bash
```

This copies every theme into `~/.config/omarchy/themes/`, replacing only folders with the same names. Then pick one with `omarchy theme set <name>`.

Some themes ship `hyprland.lua` or `foot.ini`. Installed this way (as plain folders, not git clones), Omarchy applies them, so read them first if you want to know what they do.

## Themes

| Theme | Backgrounds |
| --- | --- |
| ped-art-deco | 3 |
| ped-atompunk | 4 |
| ped-bauhaus | 4 |
| ped-boresol | 3 |
| ped-brutal | 4 |
| ped-glass | 4 |
| ped-her | 3 |
| ped-nordlys | 4 |
| ped-nosedive | 4 |
| ped-skeuo | 2 |
| ped-snofonn | 4 |
| ped-umber | 2 |

A few Wallhaven wallpapers are not included; see [WALLPAPERS.md](WALLPAPERS.md) for links.

The theme `umber-arc` is now `ped-umber`; if you installed it before, you can delete `~/.config/omarchy/themes/umber-arc` by hand.

## Remove a theme

Switch to another theme first, then:

```sh
omarchy theme remove <name>
```

or delete `~/.config/omarchy/themes/<name>`.
