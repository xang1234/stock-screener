// One loader per static page, shared by the router's lazy() and the nav
// prefetch, so a page whose code was fetched on hover is the module rendered.
export const loadStaticScanPage = () => import('./pages/StaticScanPage');
export const loadStaticBreadthPage = () => import('./pages/StaticBreadthPage');
export const loadStaticGroupsPage = () => import('./pages/StaticGroupsPage');
export const loadStaticOptionsPage = () => import('./pages/StaticOptionsPage');
export const loadStaticOptionsSymbolPage = () => import('./pages/StaticOptionsSymbolPage');
export const loadStaticScoreboardPage = () => import('./pages/StaticScoreboardPage');

const PATH_LOADERS = {
  '/scan': loadStaticScanPage,
  '/breadth': loadStaticBreadthPage,
  '/groups': loadStaticGroupsPage,
  '/options': loadStaticOptionsPage,
  '/scoreboard': loadStaticScoreboardPage,
};

export function staticLoaderForPath(pathname) {
  // Match as the router does: case-insensitive, trailing slash ignored.
  const path = pathname.toLowerCase().replace(/\/+$/, '') || '/';
  if (path.startsWith('/options/')) return loadStaticOptionsSymbolPage;
  return PATH_LOADERS[path] ?? null;
}
