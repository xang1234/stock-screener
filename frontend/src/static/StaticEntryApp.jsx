import { QueryClientProvider } from '@tanstack/react-query';

import ThemedAppRoot from '../components/App/ThemedAppRoot';
import { createAppQueryClient } from '../appQueryClient';
import StaticAppShell from './StaticAppShell';
import { staticManifestQuery } from './dataClient';

// Root for VITE_STATIC_SITE builds (vite.config.js aliases '@app-entry' here).
// It imports the shell directly and none of the live app's providers, so the
// static entry chunk carries no live code and needs no lazy hop to paint.
const queryClient = createAppQueryClient();

// Every static page waits on the manifest: fetch it before React mounts.
queryClient.prefetchQuery(staticManifestQuery);

// Static data is pre-baked JSON, so the cache is not persisted across reloads.
function StaticEntryApp() {
  return (
    <QueryClientProvider client={queryClient}>
      <ThemedAppRoot>
        <StaticAppShell />
      </ThemedAppRoot>
    </QueryClientProvider>
  );
}

export default StaticEntryApp;
