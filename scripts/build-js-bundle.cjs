/**
 * Build a single JS bundle from the split app scripts (order matters).
 * Output: static/js/app.bundle.js
 * Run: npm --prefix scripts/frontend run build
 */
const fs = require('fs');
const path = require('path');

const ROOT = path.resolve(__dirname, '..');
const STATIC_JS = path.join(ROOT, 'static', 'js');

const FILES = [
  'init.js',
  'column_names.js',
  'core.js',
  'upload.js',
  'sheet.js',
  'sample_map.js',
  'join.js',
  'preprocess.js',
  'modeling.js',
  'model_card.js',
  'cite.js',
  'keep_together.js',
  'show_when.js',
  'narrative.js',
  'inference.js',
  'run_code.js',
  'what_if.js',
  'system_check.js',
  'app.js',
];

const outPath = path.join(STATIC_JS, 'app.bundle.js');
const parts = [];

for (const name of FILES) {
  const filePath = path.join(STATIC_JS, name);
  if (!fs.existsSync(filePath)) {
    console.error('Missing:', filePath);
    process.exit(1);
  }
  const content = fs.readFileSync(filePath, 'utf8');
  parts.push(`// === ${name} ===\n${content}`);
}

const bundle = parts.join('\n\n');
fs.writeFileSync(outPath, bundle, 'utf8');
console.log('Wrote', outPath, `(${(bundle.length / 1024).toFixed(1)} KB)`);
