-- Ped Brutal: window shape and depth. Colours come from colors.toml; this file is the theme's own,
-- so Omarchy does not generate it. Hyprland reloads it on every theme switch, and the next theme's defaults return.

local active_border_color = "rgba(151515ff)"
local inactive_border_color = "rgba(151515ff)"

hl.config({
  general = {
    gaps_in = 10,
    gaps_out = 24,
    border_size = 4,
    col = {
      active_border = active_border_color,
      inactive_border = inactive_border_color,
    },
  },
  group = {
    col = {
      border_active = active_border_color,
      border_inactive = inactive_border_color,
    },
  },
  decoration = {
    rounding = 0,
    shadow = {
      enabled = true,
      range = 1,
      render_power = 1,
      offset = "9 9",
      color = "rgba(151515ff)",
      color_inactive = "rgba(15151500)",
      sharp = true,
    },
  },
})
