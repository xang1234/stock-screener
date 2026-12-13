import { useState } from 'react';
import {
  Alert,
  Button,
  MenuItem,
  Paper,
  Stack,
  TextField,
  ToggleButton,
  ToggleButtonGroup,
  Typography,
} from '@mui/material';
import AddToWatchlistMenu from '../../../components/common/AddToWatchlistMenu';
import { MAX_CUSTOM_UNIVERSE_SYMBOLS } from '../../scan/constants';

const SCOPES = [
  { key: 'all', label: 'All companies' },
  { key: 'direct', label: 'Direct exposures' },
  { key: 'selected', label: 'Selected securities' },
];

const EXCLUSIONS = [
  ['otherMarket', 'in another market', 'in other markets'],
  ['disabledMarket', 'in a market not enabled here', 'in markets not enabled here'],
  ['invalidSymbol', 'without a valid symbol', 'without a valid symbol'],
];

const plural = (count, one, many) => `${count.toLocaleString()} ${count === 1 ? one : many}`;

function blockerText({ blocker, symbols }, { scope, selectedCount, market }) {
  if (blocker === 'no_market') return 'None of these companies trade in a market enabled here.';
  if (blocker === 'too_many') {
    return `${symbols.length.toLocaleString()} symbols is more than Scan's limit of `
      + `${MAX_CUSTOM_UNIVERSE_SYMBOLS.toLocaleString()}. Narrow the list with Direct exposures or Selected securities.`;
  }
  return scope === 'selected' && selectedCount === 0
    ? 'Select the companies to use.'
    : `No company in this scope has a valid symbol in ${market}.`;
}

function listSymbols(symbols) {
  const shown = symbols.slice(0, 10).join(', ');
  return symbols.length > 10 ? `${shown} and ${symbols.length - 10} more` : shown;
}

function saveSummary({ added, alreadyPresent, skipped, unconfirmed = [] }) {
  const total = added.length + alreadyPresent.length + skipped.length + unconfirmed.length;
  return [
    `Saved ${added.length} of ${total}.`,
    alreadyPresent.length > 0 && `${alreadyPresent.length} already in the watchlist.`,
    skipped.length > 0 && `Skipped ${skipped.length} not in the active stock universe: ${listSymbols(skipped)}.`,
    unconfirmed.length > 0 && `Could not confirm ${unconfirmed.length}: ${listSymbols(unconfirmed)}.`,
  ].filter(Boolean).join(' ');
}

export function MarketSelect({ markets, market, onChange }) {
  return (
    <TextField
      select
      size="small"
      label="Market"
      value={market ?? ''}
      onChange={(event) => onChange(event.target.value)}
      sx={{ minWidth: 240 }}
    >
      {markets.map((row) => (
        <MenuItem key={row.market} value={row.market} disabled={!row.enabled}>
          {`${row.market} · ${plural(row.count, 'company', 'companies')}${row.enabled ? '' : ' · not enabled'}`}
        </MenuItem>
      ))}
    </TextField>
  );
}

export default function CompanyActionBar({
  scope,
  scopeCounts,
  onScopeChange,
  markets,
  market,
  onMarketChange,
  preflight,
  onScreen,
  handoffFailed,
  onDismissHandoffFailure,
}) {
  const [watchlistAnchor, setWatchlistAnchor] = useState(null);
  const symbolsKey = preflight.symbols.join(',');
  const [save, setSave] = useState(null);
  const saveResult = save?.symbolsKey === symbolsKey ? save.result : null;
  const blocked = Boolean(preflight.blocker);
  const exclusions = EXCLUSIONS
    .filter(([key]) => preflight.excluded[key] > 0)
    .map(([key, one, many]) => plural(preflight.excluded[key], one, many));

  return (
    <Paper variant="outlined" component="section" aria-label="Screen and save companies" sx={{ p: 1.5 }}>
      <Stack spacing={1.25}>
        <Stack direction={{ xs: 'column', md: 'row' }} spacing={1.5} alignItems={{ md: 'center' }}>
          <ToggleButtonGroup
            exclusive
            size="small"
            value={scope}
            onChange={(_, next) => next && onScopeChange(next)}
            aria-label="Companies to use"
          >
            {SCOPES.map(({ key, label }) => (
              <ToggleButton key={key} value={key} disabled={key === 'direct' && scopeCounts.direct === 0}>
                {label} ({scopeCounts[key]})
              </ToggleButton>
            ))}
          </ToggleButtonGroup>
          <MarketSelect markets={markets} market={market} onChange={onMarketChange} />
        </Stack>
        {market && (
          <Typography variant="body2" fontWeight={600}>
            {plural(preflight.symbols.length, 'symbol', 'symbols')} in {market}
            {preflight.merged > 0 && ` (${plural(preflight.merged, 'duplicate listing', 'duplicate listings')} merged)`}
          </Typography>
        )}
        {exclusions.length > 0 && (
          <Typography variant="body2" color="text.secondary">Left out: {exclusions.join(' · ')}</Typography>
        )}
        {blocked && (
          <Alert severity={preflight.blocker === 'too_many' ? 'warning' : 'info'}>
            {blockerText(preflight, { scope, selectedCount: scopeCounts.selected, market })}
          </Alert>
        )}
        {handoffFailed && (
          <Alert severity="error" onClose={onDismissHandoffFailure}>
            This list is too long for a link, and this browser blocked the storage that would carry it
            to Scan. Select fewer companies.
          </Alert>
        )}
        <Stack direction="row" spacing={1}>
          <Button variant="contained" disabled={blocked} onClick={onScreen}>Screen in Scan</Button>
          <Button variant="outlined" disabled={blocked} onClick={(event) => setWatchlistAnchor(event.currentTarget)}>
            Add to watchlist
          </Button>
        </Stack>
        {saveResult && (
          <Alert
            severity={saveResult.skipped.length > 0 || (saveResult.unconfirmed?.length ?? 0) > 0 ? 'warning' : 'success'}
            onClose={() => setSave(null)}
          >
            {saveSummary(saveResult)}
          </Alert>
        )}
      </Stack>
      <AddToWatchlistMenu
        symbols={preflight.symbols}
        anchorEl={watchlistAnchor}
        onClose={() => setWatchlistAnchor(null)}
        onSuccess={(result) => setSave({ symbolsKey, result })}
      />
    </Paper>
  );
}
