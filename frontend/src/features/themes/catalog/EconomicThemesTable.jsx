import {
  Chip,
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
  Tooltip,
  Typography,
} from '@mui/material';
import { METRICS, SORTS } from './economicCatalogModel';
import RankingValue from './RankingValue';

const [BROAD, ...CHANNELS] = METRICS;
const CHANNEL_HEADINGS = {
  technical_attention: 'Technical',
  fundamental_attention: 'Fundamental',
  narrative_attention: 'Narrative',
  emerging: 'Emerging',
};

function SortHeader({ sortKey, label, tooltip, query, onSort, align = 'left' }) {
  const active = query.sort === sortKey;
  return (
    <TableCell align={align} sortDirection={active ? query.dir : false}>
      <Tooltip describeChild title={tooltip}>
        <TableSortLabel
          active={active}
          direction={active ? query.dir : SORTS[sortKey].dir}
          onClick={() => onSort(sortKey)}
        >
          {label}
        </TableSortLabel>
      </Tooltip>
    </TableCell>
  );
}

export default function EconomicThemesTable({ rows, query, onSort, onOpen, selectedId }) {
  const header = { query, onSort };
  return (
    <TableContainer component={Paper} variant="outlined">
      <Table size="small" aria-label="Economic themes">
        <TableHead>
          <TableRow>
            <SortHeader {...header} sortKey="display_name" label="Theme" tooltip="Theme name and economic mechanism." />
            <SortHeader
              {...header}
              sortKey={BROAD.key}
              label="Global Broad Confirmation"
              tooltip={`${BROAD.description} Ranked across all markets.`}
            />
            {CHANNELS.map((metric) => (
              <SortHeader
                {...header}
                key={metric.key}
                sortKey={metric.key}
                label={CHANNEL_HEADINGS[metric.key]}
                tooltip={`${metric.label}: ${metric.description} Percentile across all markets.`}
              />
            ))}
            <SortHeader
              {...header}
              sortKey="security_count"
              label="Stocks"
              align="right"
              tooltip={query.market ? `Distinct ${query.market} constituents.` : 'Distinct constituents in every market.'}
            />
            <SortHeader
              {...header}
              sortKey="evidence_breadth"
              label="Evidence"
              tooltip="Direct and derived observations; sorts by independent source families."
            />
          </TableRow>
        </TableHead>
        <TableBody>
          {rows.map((row) => (
            <TableRow
              key={row.id}
              hover
              selected={row.id === selectedId}
              onClick={() => onOpen(row)}
              sx={{ cursor: 'pointer' }}
            >
              <TableCell sx={{ minWidth: 240, maxWidth: 420 }}>
                <Stack direction="row" spacing={1} alignItems="center">
                  {/* No handler: Enter or a click bubbles to the row. */}
                  <Link component="button" color="inherit" underline="hover" variant="subtitle2" fontWeight={700} textAlign="left">
                    {row.name ?? 'Unnamed theme'}
                  </Link>
                  <Chip size="small" variant="outlined" label={row.lifecycle ?? 'Lifecycle unavailable'} />
                </Stack>
                <Typography variant="body2" color="text.secondary" noWrap title={row.mechanism ?? undefined}>
                  {row.mechanism ?? 'Mechanism unavailable.'}
                </Typography>
              </TableCell>
              <TableCell>
                <RankingValue metric={BROAD} ranking={row.rankings[BROAD.key]} />
              </TableCell>
              {CHANNELS.map((metric) => (
                <TableCell key={metric.key}>
                  <RankingValue compact metric={metric} ranking={row.rankings[metric.key]} />
                </TableCell>
              ))}
              <TableCell align="right">{row.stockLabel}</TableCell>
              <TableCell>
                <Typography variant="body2">{row.evidenceLabel}</Typography>
                <Typography variant="caption" color="text.secondary">{row.sourceFamilyLabel}</Typography>
              </TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
    </TableContainer>
  );
}
