import { useState } from 'react';
import {
  Box,
  Button,
  Popover,
  Stack,
  TextField,
  Typography,
} from '@mui/material';
import { CHANNELS, FILTERS_CLEARED } from './economicCatalogModel';

function FilterSelect({ id, label, value, allLabel, options, onChange }) {
  return (
    <TextField
      select
      id={`economic-themes-${id}`}
      size="small"
      label={label}
      value={value}
      onChange={(event) => onChange(event.target.value)}
      SelectProps={{ native: true }}
      InputLabelProps={{ shrink: true }}
      sx={{ minWidth: 160 }}
    >
      <option value="">{allLabel}</option>
      {options.map((option) => (
        <option key={option.value} value={option.value}>{option.label}</option>
      ))}
    </TextField>
  );
}

const asOptions = (values) => values.map((value) => ({ value, label: value }));

export default function EconomicThemesFilters({ query, options, filtered, searchTickers, onChange }) {
  const [anchor, setAnchor] = useState(null);
  const more = [query.lifecycle, query.category].filter(Boolean).length;
  return (
    <Stack
      direction={{ xs: 'column', md: 'row' }}
      spacing={1.5}
      useFlexGap
      flexWrap="wrap"
      alignItems={{ md: 'center' }}
      sx={{ my: 2 }}
    >
      <TextField
        id="economic-themes-search"
        type="search"
        size="small"
        label="Search themes"
        placeholder={searchTickers ? 'Name, mechanism, alias or ticker' : 'Name, mechanism or alias'}
        value={query.q}
        onChange={(event) => onChange({ q: event.target.value })}
        sx={{ minWidth: 240 }}
      />
      <FilterSelect
        id="market"
        label="Market"
        allLabel="All markets"
        value={query.market}
        options={asOptions(options.markets)}
        onChange={(market) => onChange({ market })}
      />
      <Button variant="outlined" onClick={(event) => setAnchor(event.currentTarget)} aria-haspopup="dialog">
        {more ? `More filters (${more})` : 'More filters'}
      </Button>
      <Popover
        open={Boolean(anchor)}
        anchorEl={anchor}
        onClose={() => setAnchor(null)}
        anchorOrigin={{ vertical: 'bottom', horizontal: 'left' }}
      >
        <Stack spacing={2} sx={{ p: 2 }} role="dialog" aria-label="More filters">
          <FilterSelect
            id="lifecycle"
            label="Lifecycle"
            allLabel="All lifecycles"
            value={query.lifecycle}
            options={asOptions(options.lifecycles)}
            onChange={(lifecycle) => onChange({ lifecycle })}
          />
          <FilterSelect
            id="category"
            label="Category"
            allLabel="All categories"
            value={query.category}
            options={options.categories}
            onChange={(category) => onChange({ category })}
          />
        </Stack>
      </Popover>
      {filtered && <Button onClick={() => onChange(FILTERS_CLEARED)}>Reset filters</Button>}
      <Stack direction="row" spacing={1.5} sx={{ ml: { md: 'auto' } }}>
        {CHANNELS.map(({ key, letter, label }) => (
          <Stack key={key} direction="row" spacing={0.5} alignItems="center">
            <Box
              component="span"
              aria-hidden
              sx={{
                width: 18,
                height: 18,
                borderRadius: '50%',
                display: 'inline-flex',
                alignItems: 'center',
                justifyContent: 'center',
                fontSize: 10,
                fontWeight: 700,
                bgcolor: 'primary.main',
                color: 'primary.contrastText',
              }}
            >
              {letter}
            </Box>
            <Typography variant="caption" color="text.secondary">{label}</Typography>
          </Stack>
        ))}
      </Stack>
    </Stack>
  );
}
