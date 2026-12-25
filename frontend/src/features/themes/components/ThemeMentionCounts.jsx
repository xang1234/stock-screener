import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import {
  Alert,
  Box,
  Button,
  CircularProgress,
  Link,
  Paper,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  Typography,
} from '@mui/material';
import { getMentionCounts, getMentionCountsStatus } from '../../../api/themeMentionCounts';

const DOCS_URL = 'https://assetfeed.com/market-data/api?utm_source=github&utm_medium=pr&utm_campaign=integrations&utm_content=stock-screener';

// Renders nothing unless the server has ASSETFEED_API_KEY set.
export default function ThemeMentionCounts({ symbols }) {
  const [requested, setRequested] = useState(null);
  const unique = [...new Set(symbols.filter(Boolean))];
  const key = unique.join(',');

  const status = useQuery({
    queryKey: ['themeMentionCountsStatus'],
    queryFn: getMentionCountsStatus,
    staleTime: 5 * 60_000,
    retry: false,
  });
  const counts = useQuery({
    queryKey: ['themeMentionCounts', key],
    queryFn: () => getMentionCounts(unique),
    enabled: requested === key,
    staleTime: 60 * 60_000,
    retry: false,
  });

  if (!status.data?.enabled || unique.length === 0) return null;

  const tickers = counts.data?.tickers ?? [];
  const dates = [...new Set(tickers.flatMap((t) => t.mentions.map((row) => row.date)))].sort();

  return (
    <Paper variant="outlined" sx={{ p: 2, mb: 2 }}>
      <Typography variant="subtitle2" gutterBottom>
        Daily mentions of US tickers
      </Typography>
      <Typography variant="caption" color="text.secondary" display="block" sx={{ mb: 1 }}>
        Data from <Link href={DOCS_URL} target="_blank" rel="noopener noreferrer">AssetFeed</Link>, last {status.data.days ?? 7} days
        available. Sentiment is the average of the days that have a value, from 0 (very bearish) to 100 (very bullish).
      </Typography>

      {requested !== key && (
        <Button size="small" variant="outlined" onClick={() => setRequested(key)}>
          Load mention counts
        </Button>
      )}
      {counts.isFetching && <CircularProgress size={20} aria-label="Loading mention counts" />}
      {requested === key && counts.isError && !counts.isFetching && (
        <Alert severity="warning" action={<Button onClick={() => counts.refetch()}>Retry</Button>}>
          Could not load mention counts.
        </Alert>
      )}
      {requested === key && counts.data && (
        <Box>
          {counts.data.error && (
            <Alert
              severity="warning"
              sx={{ mb: 1 }}
              action={<Button disabled={counts.isFetching} onClick={() => counts.refetch()}>Retry</Button>}
            >
              {counts.data.error}
            </Alert>
          )}
          {tickers.length > 0 && (
            <TableContainer>
              <Table size="small">
                <TableHead>
                  <TableRow>
                    <TableCell>Ticker</TableCell>
                    {dates.map((date) => <TableCell key={date} align="right">{date.slice(5)}</TableCell>)}
                    <TableCell align="right">Total</TableCell>
                    <TableCell align="right">Sentiment</TableCell>
                  </TableRow>
                </TableHead>
                <TableBody>
                  {tickers.map((ticker) => (
                    <TableRow key={ticker.symbol}>
                      <TableCell sx={{ fontWeight: 600 }}>{ticker.symbol}</TableCell>
                      {ticker.has_data ? (
                        <>
                          {dates.map((date) => (
                            <TableCell key={date} align="right">
                              {ticker.mentions.find((row) => row.date === date)?.value ?? '-'}
                            </TableCell>
                          ))}
                          <TableCell align="right">{ticker.total_mentions}</TableCell>
                          <TableCell align="right">
                            {ticker.sentiment === null
                              ? '-'
                              : `${ticker.sentiment} (${ticker.sentiment_days} ${ticker.sentiment_days === 1 ? 'day' : 'days'})`}
                          </TableCell>
                        </>
                      ) : (
                        <TableCell colSpan={dates.length + 2} sx={{ color: 'text.secondary' }}>
                          No data
                        </TableCell>
                      )}
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </TableContainer>
          )}
          {!counts.data.error && tickers.length === 0 && (
            <Typography variant="body2" color="text.secondary">None of these tickers is a US stock.</Typography>
          )}
          {counts.data.omitted?.length > 0 && (
            <Typography variant="caption" color="text.secondary">
              {counts.data.omitted.length} more tickers are not shown.
            </Typography>
          )}
        </Box>
      )}
    </Paper>
  );
}
