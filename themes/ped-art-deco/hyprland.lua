-- Ped Art Deco: window shape and depth. Colours come from colors.toml; this file is the theme's own,
-- so Omarchy does not generate it. Hyprland reloads it on every theme switch, and the next theme's defaults return.

local active_border_color = { colors = { "rgba(f0d99aff)", "rgba(ae9671ff)", "rgba(f0d99aff)" }, angle = 90 }
local inactive_border_color = "rgba(2c5654ff)"

hl.config({
  general = {
    gaps_in = 7,
    gaps_out = 21,
    border_size = 3,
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
      range = 14,
      render_power = 3,
      offset = "0 0",
      color = "rgba(000000a0)",
      color_inactive = "rgba(00000060)",
    },
  },
})
