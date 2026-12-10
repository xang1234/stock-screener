import {
  Box,
  Chip,
  Popover,
  Stack,
  Tooltip,
  Typography,
} from '@mui/material';

const WRAP_CHIP_SX = {
  height: 'auto',
  '& .MuiChip-label': {
    whiteSpace: 'normal',
    py: 0.25,
    lineHeight: 1.3,
  },
};

function WrapVariant({ themes, emptyText }) {
  if (!themes?.length) {
    return (
      <Typography variant="caption" color="text.secondary">
        {emptyText}
      </Typography>
    );
  }
  return (
    <Stack direction="row" spacing={0.75} flexWrap="wrap" useFlexGap>
      {themes.map((theme, i) => (
        <Chip
          key={`${theme}-${i}`}
          label={theme}
          size="small"
          variant="outlined"
          color="primary"
          sx={WRAP_CHIP_SX}
        />
      ))}
    </Stack>
  );
}

// The full theme list for one row. The results table renders a single
// instance for whichever row's "+N" chip was clicked.
export function MarketThemesPopover({ themes, anchorEl, onClose }) {
  return (
    <Popover
      open={Boolean(anchorEl)}
      anchorEl={anchorEl}
      onClose={(event) => {
        event?.stopPropagation?.();
        onClose();
      }}
      anchorOrigin={{ vertical: 'bottom', horizontal: 'left' }}
      transformOrigin={{ vertical: 'top', horizontal: 'left' }}
      slotProps={{
        paper: {
          sx: { p: 1.25, maxWidth: 320 },
          onClick: (e) => e.stopPropagation(),
        },
      }}
    >
      <Typography
        variant="caption"
        color="text.secondary"
        sx={{ display: 'block', mb: 0.5 }}
      >
        Market Themes ({themes?.length ?? 0})
      </Typography>
      <Stack direction="row" spacing={0.75} flexWrap="wrap" useFlexGap>
        {(themes || []).map((theme, i) => (
          <Chip
            key={`${theme}-${i}`}
            label={theme}
            size="small"
            variant="outlined"
            color="primary"
            sx={WRAP_CHIP_SX}
          />
        ))}
      </Stack>
    </Popover>
  );
}

function CompactVariant({ themes, maxInlineChips, onShowAll }) {
  if (!themes?.length) {
    return <Typography component="span" variant="body2" color="text.secondary">-</Typography>;
  }

  const inline = themes.slice(0, maxInlineChips);
  const overflow = themes.length - inline.length;
  const tooltipText = themes.join(' · ');

  const handleOpen = (event) => {
    event.stopPropagation();
    onShowAll?.(event);
  };

  // Intentionally no onClick on this Box: clicks on visible chips should
  // still bubble to the TableRow handler (open-chart on row click), matching
  // every other text cell. Only the +N chip stops propagation, so opening
  // the theme list doesn't also open the chart.
  return (
    <Tooltip title={tooltipText} placement="top" arrow>
      <Box sx={{ display: 'inline-flex', alignItems: 'center', gap: 0.5, maxWidth: '100%' }}>
        {inline.map((theme, i) => (
          <Chip
            key={`${theme}-${i}`}
            label={theme}
            size="small"
            variant="outlined"
            color="primary"
            sx={{
              height: 20,
              fontSize: '0.7rem',
              maxWidth: 110,
              '& .MuiChip-label': { px: 0.75 },
            }}
          />
        ))}
        {overflow > 0 && (
          <Chip
            label={`+${overflow}`}
            size="small"
            variant="outlined"
            onClick={handleOpen}
            sx={{
              height: 20,
              fontSize: '0.7rem',
              cursor: 'pointer',
              '& .MuiChip-label': { px: 0.75 },
            }}
          />
        )}
      </Box>
    </Tooltip>
  );
}

export default function MarketThemesList({
  themes,
  variant = 'wrap',
  maxInlineChips = 1,
  emptyText = 'No market taxonomy themes are available for this symbol.',
  onShowAll,
}) {
  if (variant === 'compact') {
    return <CompactVariant themes={themes} maxInlineChips={maxInlineChips} onShowAll={onShowAll} />;
  }
  return <WrapVariant themes={themes} emptyText={emptyText} />;
}
