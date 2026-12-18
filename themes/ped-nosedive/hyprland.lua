-- Ped Nosedive: window shape and depth. Colours come from colors.toml; this file is the theme's own,
-- so Omarchy does not generate it. Hyprland reloads it on every theme switch, and the next theme's defaults return.

local active_border_color = { colors = { "rgba(e2a3b6ff)", "rgba(c4ade0ff)" }, angle = 45 }
local inactive_border_color = "rgba(e9d3d6ff)"

hl.config({
  general = {
    gaps_in = 10,
    gaps_out = 28,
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
    rounding = 24,
    shadow = {
      enabled = true,
      range = 40,
      render_power = 2,
      offset = "0 12",
      color = "rgba(975d782a)",
      color_inactive = "rgba(975d7814)",
    },
  },
})
