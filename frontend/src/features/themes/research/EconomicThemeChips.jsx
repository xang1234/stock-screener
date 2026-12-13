import { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { Box, Chip, Menu, MenuItem } from '@mui/material';
import { humanize, openedFrom, themePath } from './researchModel';

const CHIP_SX = { height: 20, fontSize: '0.7rem', maxWidth: 130, '& .MuiChip-label': { px: 0.75 } };
const stopPropagation = (event) => event.stopPropagation();
const themeTitle = (theme) => [
  theme.display_name || 'Unnamed theme',
  theme.exposure_kinds.map(humanize).join(', '),
].filter(Boolean).join(' · ');

export default function EconomicThemeChips({ themes, generationId }) {
  const navigate = useNavigate();
  const [menuAnchor, setMenuAnchor] = useState(null);
  if (!themes.length) return '-';
  // Read at click time: the Scan page rewrites its query string outside the router.
  const open = (theme) => (event) => {
    event.stopPropagation();
    navigate(themePath(theme.economic_theme_id, generationId), { state: openedFrom(window.location, 'Scan') });
  };
  const [first, ...rest] = themes;
  return (
    <Box sx={{ display: 'inline-flex', alignItems: 'center', gap: 0.5, maxWidth: '100%' }}>
      <Chip
        size="small"
        variant="outlined"
        color="secondary"
        label={first.display_name || 'Unnamed theme'}
        title={themeTitle(first)}
        onClick={open(first)}
        sx={CHIP_SX}
      />
      {rest.length > 0 && (
        <Chip
          size="small"
          variant="outlined"
          label={`+${rest.length}`}
          aria-label={`All ${themes.length} economic themes`}
          onClick={(event) => {
            event.stopPropagation();
            setMenuAnchor(event.currentTarget);
          }}
          sx={CHIP_SX}
        />
      )}
      {menuAnchor && (
        // Portal clicks still bubble to the row, which would open the chart.
        <Menu open anchorEl={menuAnchor} onClose={() => setMenuAnchor(null)} onClick={stopPropagation}>
          {themes.map((theme) => (
            <MenuItem key={theme.economic_theme_id} onClick={open(theme)} title={themeTitle(theme)}>
              {theme.display_name || 'Unnamed theme'}
            </MenuItem>
          ))}
        </Menu>
      )}
    </Box>
  );
}
