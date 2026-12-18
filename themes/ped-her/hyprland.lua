-- Ped Her: window shape and depth. Colours come from colors.toml; this file is the theme's own,
-- so Omarchy does not generate it. Hyprland reloads it on every theme switch, and the next theme's defaults return.

local active_border_color = "rgba(bd4639ff)"
local inactive_border_color = "rgba(d8c6b5ff)"

hl.config({
  general = {
    gaps_in = 8,
    gaps_out = 20,
    border_size = 2,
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
    rounding = 10,
    shadow = {
      enabled = true,
      range = 26,
      render_power = 3,
      offset = "0 6",
      color = "rgba(46382f38)",
      color_inactive = "rgba(46382f1c)",
    },
  },
})
