import {
  Button,
  Stack,
  TextField,
  ToggleButton,
  ToggleButtonGroup,
} from '@mui/material';
import { FILTERS_CLEARED, SORTS } from './economicCatalogModel';

const SORT_OPTIONS = Object.entries(SORTS).map(([value, { label }]) => ({ value, label }));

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
      {allLabel && <option value="">{allLabel}</option>}
      {options.map((option) => (
        <option key={option.value} value={option.value}>{option.label}</option>
      ))}
    </TextField>
  );
}

const asOptions = (values) => values.map((value) => ({ value, label: value }));

export default function EconomicThemesFilters({ query, options, filtered, onChange }) {
  return (
    <Stack
      direction={{ xs: 'column', md: 'row' }}
      spacing={1.5}
      useFlexGap
      flexWrap="wrap"
      alignItems={{ md: 'center' }}
      sx={{ mb: 2 }}
    >
      <TextField
        id="economic-themes-search"
        type="search"
        size="small"
        label="Search themes"
        placeholder="Name, mechanism or alias"
        value={query.q}
        onChange={(event) => onChange({ q: event.target.value })}
        sx={{ minWidth: 220 }}
      />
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
      <FilterSelect
        id="market"
        label="Constituent market"
        allLabel="All markets"
        value={query.market}
        options={asOptions(options.markets)}
        onChange={(market) => onChange({ market })}
      />
      <FilterSelect
        id="sort"
        label="Sort by"
        value={query.sort}
        options={SORT_OPTIONS}
        onChange={(sort) => onChange({ sort })}
      />
      <Button
        variant="outlined"
        onClick={() => onChange({ dir: query.dir === 'asc' ? 'desc' : 'asc' })}
      >
        {query.dir === 'asc' ? 'Ascending' : 'Descending'}
      </Button>
      <ToggleButtonGroup
        exclusive
        size="small"
        value={query.view}
        onChange={(_, view) => view && onChange({ view })}
        aria-label="Layout"
      >
        <ToggleButton value="table">Table</ToggleButton>
        <ToggleButton value="cards">Cards</ToggleButton>
      </ToggleButtonGroup>
      {filtered && <Button onClick={() => onChange(FILTERS_CLEARED)}>Reset filters</Button>}
    </Stack>
  );
}
