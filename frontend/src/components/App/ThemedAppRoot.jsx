import { useEffect, useMemo } from 'react';
import { CssBaseline, ThemeProvider, createTheme } from '@mui/material';

import AppErrorBoundary from './AppErrorBoundary';
import { getDesignTokens, useColorMode } from '../../theme';
import { ColorModeContext } from '../../contexts/ColorModeContext';

// Color mode, MUI theme and the error boundary, shared by the live App and the
// static-site entry.
function ThemedAppRoot({ children }) {
  const { mode, toggleColorMode } = useColorMode();
  const colorMode = useMemo(() => ({ mode, toggleColorMode }), [mode, toggleColorMode]);

  const theme = useMemo(() => createTheme(getDesignTokens(mode)), [mode]);

  // Keep the pre-React background (index.css) and the mobile browser bar in step.
  useEffect(() => {
    document.documentElement.dataset.colorMode = mode;
    document.querySelector('meta[name="theme-color"]')
      ?.setAttribute('content', theme.palette.background.paper);
  }, [mode, theme]);

  return (
    <ColorModeContext.Provider value={colorMode}>
      <ThemeProvider theme={theme}>
        <CssBaseline />
        <AppErrorBoundary>{children}</AppErrorBoundary>
      </ThemeProvider>
    </ColorModeContext.Provider>
  );
}

export default ThemedAppRoot;
