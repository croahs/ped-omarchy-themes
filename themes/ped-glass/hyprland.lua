-- Ped Glass: window shape and depth. Colours come from colors.toml; this file is the theme's own,
-- so Omarchy does not generate it. Hyprland reloads it on every theme switch, and the next theme's defaults return.

local active_border_color = { colors = { "rgba(ffffffee)", "rgba(17566c99)" }, angle = 135 }
local inactive_border_color = "rgba(ffffff77)"

hl.config({
  general = {
    gaps_in = 8,
    gaps_out = 18,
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
    rounding = 16,
    shadow = {
      enabled = true,
      range = 32,
      render_power = 2,
      offset = "0 10",
      color = "rgba(132f4330)",
      color_inactive = "rgba(132f4318)",
    },
    blur = {
      enabled = true,
      size = 8,
      passes = 3,
      new_optimizations = true,
      popups = true,
    },
  },
})

hl.layer_rule({ match = { namespace = "^omarchy-menu$" }, blur = true, ignore_alpha = 0.3 })

hl.layer_rule({ match = { namespace = "^omarchy-notifications$" }, blur = true, ignore_alpha = 0.3 })

hl.layer_rule({ match = { namespace = "^omarchy-clipboard$" }, blur = true, ignore_alpha = 0.3 })

hl.layer_rule({ match = { namespace = "^omarchy-emojis$" }, blur = true, ignore_alpha = 0.3 })

hl.layer_rule({ match = { namespace = "^omarchy-osd$" }, blur = true, ignore_alpha = 0.3 })

hl.layer_rule({ match = { namespace = "^omarchy-polkit$" }, blur = true, ignore_alpha = 0.3 })
