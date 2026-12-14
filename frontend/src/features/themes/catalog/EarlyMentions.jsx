import { Box, Chip, Paper, Stack, Typography } from '@mui/material';
import { plural } from './economicCatalogModel';

export default function EarlyMentions({ rows, total, noStocks, open, onOpen }) {
  return (
    <Paper variant="outlined" component="details" open={open || undefined} sx={{ p: 1.5 }}>
      <Box component="summary" sx={{ cursor: 'pointer' }}>
        <Typography component="span" fontWeight={700}>{plural(total, 'early mention')}</Typography>
        <Typography component="span" color="text.secondary">
          {' · seen in evidence but too thin to rank in any lens yet'}
          {noStocks > 0 && ` · ${noStocks} ${noStocks === 1 ? 'has' : 'have'} no listed stocks`}
        </Typography>
      </Box>
      <Stack direction="row" spacing={1} useFlexGap flexWrap="wrap" sx={{ mt: 1.5 }}>
        {rows.length === 0 && <Typography color="text.secondary">No early mention matches these filters.</Typography>}
        {rows.map((row) => (
          <Chip
            key={row.id}
            size="small"
            variant="outlined"
            aria-label={`${row.name ?? 'Unnamed theme'}: ${row.stockLabel}`}
            onClick={() => onOpen(row)}
            label={(
              <>
                <span>{row.name ?? 'Unnamed theme'}</span>
                <Box component="span" sx={{ ml: 0.75, color: 'text.secondary' }}>{row.stockCount ?? '—'}</Box>
              </>
            )}
          />
        ))}
      </Stack>
    </Paper>
  );
}
