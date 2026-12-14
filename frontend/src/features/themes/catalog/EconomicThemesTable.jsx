import {
  Link,
  Paper,
  Stack,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  TableSortLabel,
  Typography,
} from '@mui/material';
import { formatSpread, signColor } from '../research/marketContextModel';
import { TABLE_SORTS, leadLens, lensOf } from './economicCatalogModel';
import { ChannelDots } from './SignalMeter';
import { ThemeBadges } from './ThemeRow';

function SortHeader({ sortKey, query, onSort, align = 'left', children }) {
  const active = query.sort === sortKey;
  return (
    <TableCell align={align} sortDirection={active ? query.dir : false}>
      <TableSortLabel
        active={active}
        direction={active ? query.dir : TABLE_SORTS[sortKey].dir}
        onClick={() => onSort(sortKey)}
      >
        {children ?? TABLE_SORTS[sortKey].label}
      </TableSortLabel>
    </TableCell>
  );
}

export default function EconomicThemesTable({ rows, query, onSort, onOpen, selectedId, benchmark }) {
  const header = { query, onSort };
  return (
    <TableContainer component={Paper} variant="outlined">
      <Table size="small" aria-label="Economic themes">
        <TableHead>
          <TableRow>
            <SortHeader {...header} sortKey="display_name" />
            <TableCell>Signals</TableCell>
            <SortHeader {...header} sortKey="lead" align="right" />
            <SortHeader {...header} sortKey="security_count" align="right" />
            <SortHeader {...header} sortKey="evidence_breadth" align="right" />
            {benchmark && (
              <SortHeader {...header} sortKey="rel_return_21d" align="right">21d vs {benchmark}</SortHeader>
            )}
          </TableRow>
        </TableHead>
        <TableBody>
          {rows.map((row) => {
            const lead = leadLens(row);
            return (
              <TableRow
                key={row.id}
                hover
                selected={row.id === selectedId}
                onClick={() => onOpen(row)}
                sx={{ cursor: 'pointer' }}
              >
                <TableCell sx={{ minWidth: 220 }}>
                  <Stack direction="row" spacing={1} alignItems="center" flexWrap="wrap" useFlexGap>
                    <Link component="button" type="button" color="inherit" underline="hover" variant="subtitle2" fontWeight={700} textAlign="left">
                      {row.name ?? 'Unnamed theme'}
                    </Link>
                    <ThemeBadges lifecycle={row.lifecycle} emerging={row.rankings.emerging.ranked} isNew={row.isNew} />
                  </Stack>
                </TableCell>
                <TableCell>
                  {row.ranked ? <ChannelDots row={row} /> : <Typography variant="body2" color="text.secondary">Early mention</Typography>}
                </TableCell>
                <TableCell align="right">
                  {lead ? `${lensOf(lead.key).short} #${lead.ranking.rank}` : '—'}
                </TableCell>
                <TableCell align="right">{row.stockCount ?? '—'}</TableCell>
                <TableCell align="right">{row.sourceFamilies ?? '—'}</TableCell>
                {benchmark && (
                  <TableCell align="right">
                    {row.price?.rel21 != null
                      ? <Typography variant="body2" color={signColor(row.price.rel21)}>{formatSpread(row.price.rel21)}</Typography>
                      : '—'}
                  </TableCell>
                )}
              </TableRow>
            );
          })}
        </TableBody>
      </Table>
    </TableContainer>
  );
}
