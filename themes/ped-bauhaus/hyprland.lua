-- Ped Bauhaus: window shape and depth. Colours come from colors.toml; this file is the theme's own,
-- so Omarchy does not generate it. Hyprland reloads it on every theme switch, and the next theme's defaults return.

local active_border_color = "rgba(b62e25ff)"
local inactive_border_color = "rgba(202321ff)"

hl.config({
  general = {
    gaps_in = 8,
    gaps_out = 16,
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
      enabled = false,
    },
  },
})
