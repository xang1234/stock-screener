import { existsSync, readFileSync, statSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';

const STATIC_IMPORT = /(?:^|\n)\s*(?:import|export)\s[^;]*?from\s*['"]([^'"]+)['"]|(?:^|\n)\s*import\s*['"]([^'"]+)['"]/g;
const EXTENSIONS = ['', '.js', '.jsx', '/index.js', '/index.jsx'];

const resolveLocal = (fromFile, spec) => EXTENSIONS
  .map((ext) => resolve(dirname(fromFile), spec) + ext)
  .find((path) => existsSync(path) && statSync(path).isFile());

// Packages reachable from `entry` through static imports only; React.lazy's
// dynamic import() is where the page's chunk ends.
function staticPackages(entry) {
  const seen = new Set();
  const packages = new Set();
  const visit = (file) => {
    if (seen.has(file)) return;
    seen.add(file);
    for (const [, fromSpec, bareSpec] of readFileSync(file, 'utf8').matchAll(STATIC_IMPORT)) {
      const spec = fromSpec || bareSpec;
      if (spec.startsWith('.')) {
        const target = resolveLocal(file, spec);
        if (target) visit(target);
      } else {
        packages.add(spec);
      }
    }
  };
  visit(entry);
  return [...packages];
}

describe('GroupRankingsPage chunk', () => {
  it('reaches the chart libraries only through lazy imports', () => {
    const page = resolve(dirname(fileURLToPath(import.meta.url)), 'GroupRankingsPage.jsx');
    const chartPackages = staticPackages(page)
      .filter((spec) => /^(recharts|lightweight-charts)(\/|$)/.test(spec));

    expect(chartPackages).toEqual([]);
  });
});
