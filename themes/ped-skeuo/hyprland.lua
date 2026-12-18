-- Ped Skeuo: window shape and depth. Colours come from colors.toml; this file is the theme's own,
-- so Omarchy does not generate it. Hyprland reloads it on every theme switch, and the next theme's defaults return.

local active_border_color = { colors = { "rgba(ecd08cff)", "rgba(8a6a3aff)" }, angle = 90 }
local inactive_border_color = "rgba(4e4032ff)"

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
    rounding = 8,
    shadow = {
      enabled = true,
      range = 22,
      render_power = 3,
      offset = "0 6",
      color = "rgba(000000b0)",
      color_inactive = "rgba(00000070)",
    },
  },
})
