"""Run the editor's own spec converters (TypeScript) from the contract probes.

The agent replies with a spec; the editor turns it into a diagram with
``ClassDiagramConverter`` / ``ComponentDiagramConverter``, and BESSER's backend
reads that diagram. The probes run the editor's converter itself, bundled with
esbuild, so the diagram they hand to BESSER is the one a user's editor would
send, in whatever format the editor writes (v4 ``{nodes, edges}`` since 9.0).

Where the editor is: ``EDITOR_CHECKOUT`` (a checkout of besser-web-modeling-editor
after ``npm ci``), else the frontend submodule of the workspace sibling BESSER.
``convert`` returns None when Node, the checkout or esbuild is missing; the
caller turns that into a skip, which the CI workflow does not accept.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess

_CONVERTERS = "packages/webapp/src/main/features/assistant/services/converters"

_SCRIPT = """
const { buildSync } = require('esbuild');
const fs = require('fs');
const bundle = buildSync({entryPoints: [process.argv[1]], bundle: true,
  platform: 'node', format: 'cjs', write: false,
  loader: {'.css': 'empty'}, logLevel: 'silent'}).outputFiles[0].text;
// The library touches the DOM when it loads (it measures text on a canvas).
const dom = new (require('jsdom').JSDOM)('');
for (const key of ['window', 'document', 'navigator', 'HTMLElement', 'Element', 'Node']) {
  if (!(key in globalThis) || key === 'window') {
    Object.defineProperty(globalThis, key, {value: key === 'window' ? dom.window : dom.window[key], configurable: true});
  }
}
const loaded = {exports: {}};
new Function('module', 'exports', 'require', bundle)(loaded, loaded.exports, require);
const spec = JSON.parse(fs.readFileSync(0, 'utf8'));
const [file, name, method] = process.argv.slice(1);
try {
  const out = method ? new loaded.exports[name]()[method](spec) : loaded.exports[name](spec);
  process.stdout.write(JSON.stringify(out));
} catch (error) {
  process.stdout.write(JSON.stringify({__refused: String(error && error.message || error)}));
}
"""


def editor_root():
    env = os.environ.get("EDITOR_CHECKOUT")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "BESSER/besser/utilities/web_modeling_editor/frontend"


class EditorRefused(Exception):
    """The editor's own code threw: it would not draw this diagram."""


def _run(source, name, method, value):
    root = editor_root()
    if not shutil.which("node") or not (root / "node_modules/esbuild").is_dir():
        return None
    args = ["node", "-e", _SCRIPT, str(root / source), name] + ([method] if method else [])
    result = subprocess.run(args, cwd=root, input=json.dumps(value), capture_output=True,
                            text=True, timeout=60)
    assert result.returncode == 0, result.stderr[-2000:]
    out = json.loads(result.stdout)
    if isinstance(out, dict) and "__refused" in out:
        raise EditorRefused(out["__refused"])
    return out


def convert(converter, spec):
    """The editor's ``<converter>.convertCompleteSystem(spec)``, or None if it cannot run."""
    return _run(f"{_CONVERTERS}/{converter}.ts", converter, "convertCompleteSystem", spec)


def migrate_class_diagram(diagram):
    """The editor's v3 -> v4 migration of a saved class diagram, or None if it cannot run."""
    return _run("packages/library/lib/utils/versionConverter.ts", "migrateClassDiagramV3ToV4", None, diagram)
