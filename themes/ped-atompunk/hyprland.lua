-- Ped Atompunk: window shape and depth. Colours come from colors.toml; this file is the theme's own,
-- so Omarchy does not generate it. Hyprland reloads it on every theme switch, and the next theme's defaults return.

local active_border_color = { colors = { "rgba(f5f5efff)", "rgba(8f9c97ff)", "rgba(f5f5efff)" }, angle = 45 }
local inactive_border_color = "rgba(52645bff)"

hl.config({
  general = {
    gaps_in = 6,
    gaps_out = 14,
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
    rounding = 14,
    shadow = {
      enabled = true,
      range = 18,
      render_power = 3,
      offset = "0 5",
      color = "rgba(00000090)",
      color_inactive = "rgba(00000050)",
    },
  },
})
