/**
 * Add to Watchlist Menu Component
 *
 * A reusable dropdown menu for adding stock(s) to a watchlist.
 * Shows existing watchlists and allows creating a new one.
 *
 * Props:
 * - symbols: string | string[] - Symbol(s) to add
 * - trigger: ReactNode - Optional custom trigger element (default: PlaylistAddIcon button)
 * - onSuccess: ({ added, alreadyPresent, skipped }) => void - Callback after a
 *   successful add, with the symbols saved, already in the watchlist, and
 *   skipped by the server (not in the active universe)
 * - size: 'small' | 'medium' - Button size
 * - anchorEl, onClose: pass both to drive the menu from outside (no trigger is
 *   rendered), e.g. one menu per table opened by each row's AddToWatchlistButton
 */
import { useEffect, useState } from 'react';
import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import {
  IconButton,
  Menu,
  MenuItem,
  ListItemIcon,
  ListItemText,
  Divider,
  TextField,
  Box,
  Typography,
  CircularProgress,
  Tooltip,
  Alert,
} from '@mui/material';
import PlaylistAddIcon from '@mui/icons-material/PlaylistAdd';
import AddIcon from '@mui/icons-material/Add';
import CheckIcon from '@mui/icons-material/Check';
import {
  getWatchlists,
  getWatchlistMemberships,
  createWatchlist,
  addItem,
  bulkAddItems,
} from '../../api/userWatchlists';
import { invalidateWatchlistItems } from '../../api/userWatchlistQueries';
import { getErrorMessage } from '../../utils/errorMessage';

export function AddToWatchlistButton({ size = 'small', onClick }) {
  return (
    <Tooltip title="Add to watchlist">
      <IconButton
        size={size}
        onClick={onClick}
        sx={{ p: size === 'small' ? 0.25 : undefined }}
      >
        <PlaylistAddIcon fontSize={size} />
      </IconButton>
    </Tooltip>
  );
}

function AddToWatchlistMenu({
  symbols,
  trigger,
  onSuccess,
  size = 'small',
  anchorEl: controlledAnchorEl,
  onClose,
}) {
  const [ownAnchorEl, setAnchorEl] = useState(null);
  const [newWatchlistName, setNewWatchlistName] = useState('');
  const [showNewInput, setShowNewInput] = useState(false);
  const queryClient = useQueryClient();

  const controlled = controlledAnchorEl !== undefined;
  const anchorEl = controlled ? controlledAnchorEl : ownAnchorEl;
  const open = Boolean(anchorEl);

  // Normalize symbols to array
  const symbolList = Array.isArray(symbols) ? symbols : [symbols];
  const normalizedSymbols = [...new Set(symbolList.map(
    (symbol) => symbol.trim().replace(/^\$+/, '').toUpperCase(),
  ))];
  const membershipQueryKey = ['userWatchlistMemberships', normalizedSymbols];

  // Fetch watchlists
  const {
    data: watchlistsData,
    isLoading: isWatchlistsLoading,
    error: watchlistsError,
  } = useQuery({
    queryKey: ['userWatchlists'],
    queryFn: getWatchlists,
    enabled: open,
  });

  const {
    data: membershipData,
    isFetching: isMembershipFetching,
    error: membershipError,
  } = useQuery({
    queryKey: membershipQueryKey,
    queryFn: () => getWatchlistMemberships(normalizedSymbols),
    enabled: open && normalizedSymbols.length > 0,
    // Always stale, so every open refetches, however the menu was opened.
    staleTime: 0,
  });

  const watchlists = watchlistsData?.watchlists || [];
  const memberships = membershipData?.memberships || {};

  const recordMembership = (watchlistId, querySymbols, symbolsToRecord = querySymbols) => {
    queryClient.setQueryData(['userWatchlistMemberships', querySymbols], (current) => {
      const nextMemberships = { ...(current?.memberships || {}) };
      symbolsToRecord.forEach((symbol) => {
        nextMemberships[symbol] = [
          ...new Set([...(nextMemberships[symbol] || []), watchlistId]),
        ];
      });
      return { memberships: nextMemberships };
    });
  };

  // Create watchlist mutation
  const createMutation = useMutation({
    mutationFn: ({ data }) => createWatchlist(data),
    onSuccess: async (newWatchlist, variables) => {
      queryClient.invalidateQueries({ queryKey: ['userWatchlists'] });
      setNewWatchlistName('');
      setShowNewInput(false);
      // Add symbols to the new watchlist
      await handleAddToWatchlist(newWatchlist.id, variables.symbols, variables.onSuccess);
    },
  });

  // Add item mutation (single)
  const addItemMutation = useMutation({
    mutationFn: ({ watchlistId, data }) => addItem(watchlistId, data),
    onSuccess: (item, variables) => {
      invalidateWatchlistItems(queryClient, variables.watchlistId);
      recordMembership(variables.watchlistId, [variables.data.symbol]);
      variables.onSuccess?.({ added: [item.symbol], alreadyPresent: [], skipped: [] });
    },
  });

  const bulkAddMutation = useMutation({
    mutationFn: async ({ watchlistId, symbols: targetSymbols, saved }) => {
      const addedItems = await bulkAddItems(watchlistId, targetSymbols);
      const added = addedItems.map((item) => item.symbol);
      const addedSet = new Set(added);
      const savedSet = new Set(saved);
      const missed = targetSymbols.filter((symbol) => !addedSet.has(symbol));
      const knownPresent = missed.filter((symbol) => savedSet.has(symbol));
      const unconfirmed = missed.filter((symbol) => !savedSet.has(symbol));
      if (unconfirmed.length === 0) {
        return { added, alreadyPresent: knownPresent, skipped: [], unconfirmed: [] };
      }
      try {
        const refreshed = await getWatchlistMemberships(unconfirmed);
        const fresh = refreshed?.memberships || {};
        const newlyPresent = unconfirmed.filter((symbol) => fresh[symbol]?.includes(watchlistId));
        const skipped = unconfirmed.filter((symbol) => !fresh[symbol]?.includes(watchlistId));
        return {
          added,
          alreadyPresent: [...knownPresent, ...newlyPresent],
          skipped,
          unconfirmed: [],
        };
      } catch {
        return { added, alreadyPresent: knownPresent, skipped: [], unconfirmed };
      }
    },
    onSuccess: ({ added, alreadyPresent, skipped, unconfirmed }, variables) => {
      invalidateWatchlistItems(queryClient, variables.watchlistId);
      recordMembership(variables.watchlistId, variables.symbols, [...added, ...alreadyPresent]);
      variables.onSuccess?.({
        added,
        alreadyPresent,
        skipped,
        ...(unconfirmed.length > 0 ? { unconfirmed } : {}),
      });
    },
  });

  // However the menu closes (its own backdrop, or a parent dropping the
  // anchor), the next open starts clean: a table-wide menu reopened for
  // another row must not show this row's error or half-typed name. Idle
  // mutations are skipped, since a reset re-renders even when nothing changed.
  const { reset: resetCreate, isIdle: createIdle } = createMutation;
  const { reset: resetAddItem, isIdle: addItemIdle } = addItemMutation;
  const { reset: resetBulkAdd, isIdle: bulkAddIdle } = bulkAddMutation;
  useEffect(() => {
    if (open) return;
    setShowNewInput(false);
    setNewWatchlistName('');
    if (!createIdle) resetCreate();
    if (!addItemIdle) resetAddItem();
    if (!bulkAddIdle) resetBulkAdd();
  }, [open, createIdle, addItemIdle, bulkAddIdle, resetCreate, resetAddItem, resetBulkAdd]);

  const handleClick = (event) => {
    event.stopPropagation();
    setAnchorEl(event.currentTarget);
  };

  const handleClose = () => {
    setAnchorEl(null);
    onClose?.();
  };

  const handleAddToWatchlist = async (
    watchlistId,
    targetSymbols = normalizedSymbols,
    callback = onSuccess,
  ) => {
    if (targetSymbols.length === 1) {
      addItemMutation.mutate({
        watchlistId,
        data: { symbol: targetSymbols[0] },
        onSuccess: callback,
      });
    } else {
      bulkAddMutation.mutate({
        watchlistId,
        symbols: targetSymbols,
        saved: targetSymbols.filter((symbol) => memberships[symbol]?.includes(watchlistId)),
        onSuccess: callback,
      });
    }
  };

  const handleCreateAndAdd = () => {
    if (newWatchlistName.trim()) {
      createMutation.mutate({
        data: { name: newWatchlistName.trim() },
        symbols: normalizedSymbols,
        onSuccess,
      });
    }
  };

  const isPending = addItemMutation.isPending || bulkAddMutation.isPending || createMutation.isPending;
  const isLoading = isWatchlistsLoading || isMembershipFetching;
  const visibleError = watchlistsError
    || membershipError
    || addItemMutation.error
    || bulkAddMutation.error
    || createMutation.error;

  return (
    <>
      {controlled ? null : trigger ? (
        <Box onClick={handleClick}>{trigger}</Box>
      ) : (
        <AddToWatchlistButton size={size} onClick={handleClick} />
      )}

      <Menu
        anchorEl={anchorEl}
        open={open}
        onClose={handleClose}
        onClick={(e) => e.stopPropagation()}
        PaperProps={{
          sx: { minWidth: 200, maxHeight: 400 },
        }}
      >
        <Box sx={{ px: 2, py: 1 }}>
          <Typography variant="caption" color="text.secondary">
            Add {symbolList.length > 1 ? `${symbolList.length} stocks` : symbolList[0]} to:
          </Typography>
        </Box>

        <Divider />

        {visibleError && (
          <Alert severity="error" sx={{ mx: 1, my: 1 }}>
            {getErrorMessage(visibleError, 'Unable to update watchlist')}
          </Alert>
        )}

        {isLoading ? (
          <Box display="flex" justifyContent="center" py={2}>
            <CircularProgress size={24} />
          </Box>
        ) : (
          <>
            {watchlists.map((watchlist) => {
              const alreadyAdded = normalizedSymbols.every(
                (symbol) => memberships[symbol]?.includes(watchlist.id),
              );
              return (
                <MenuItem
                  key={watchlist.id}
                  onClick={() => {
                    if (!alreadyAdded) handleAddToWatchlist(watchlist.id);
                  }}
                  disabled={isPending || Boolean(membershipError) || alreadyAdded}
                >
                  <ListItemText
                    primary={watchlist.name}
                    secondary={alreadyAdded ? 'Already added' : undefined}
                  />
                  {alreadyAdded && (
                    <ListItemIcon sx={{ minWidth: 'auto', ml: 1 }}>
                      <CheckIcon fontSize="small" color="success" />
                    </ListItemIcon>
                  )}
                </MenuItem>
              );
            })}

            {watchlists.length === 0 && (
              <Box sx={{ px: 2, py: 1 }}>
                <Typography variant="body2" color="text.secondary">
                  No watchlists yet
                </Typography>
              </Box>
            )}
          </>
        )}

        <Divider />

        {showNewInput ? (
          <Box sx={{ px: 1.5, py: 1, display: 'flex', gap: 0.5 }}>
            <TextField
              size="small"
              placeholder="Watchlist name"
              value={newWatchlistName}
              onChange={(e) => setNewWatchlistName(e.target.value)}
              onKeyPress={(e) => e.key === 'Enter' && handleCreateAndAdd()}
              autoFocus
              sx={{ flex: 1, '& .MuiInputBase-input': { fontSize: '0.875rem' } }}
            />
            <IconButton
              size="small"
              onClick={handleCreateAndAdd}
              disabled={!newWatchlistName.trim() || isPending}
              color="primary"
            >
              <AddIcon fontSize="small" />
            </IconButton>
          </Box>
        ) : (
          <MenuItem onClick={() => setShowNewInput(true)}>
            <ListItemIcon>
              <AddIcon fontSize="small" />
            </ListItemIcon>
            <ListItemText primary="Create new watchlist" />
          </MenuItem>
        )}
      </Menu>
    </>
  );
}

export default AddToWatchlistMenu;
