"""
bh_setup.py

``basehugger.py setup``: prepare a machine to run basehugger.

    1. Create the conda environment from basehugger-3-11.yml (skipped if it exists)
    2. Download Dorado and its basecalling model (or register an existing install)
    3. Save the Dorado paths to basehugger_config.json so ``prepare`` finds them
    4. Check that everything is in place, using the environment's Python

This module uses only the Python standard library, so ``setup`` runs with any
Python 3 before the conda environment exists.

    python3 basehugger.py setup
    python3 basehugger.py setup --use-dorado ~/dorado-0.8.0-linux-x64/bin/dorado
    python3 basehugger.py setup --check

By: J. R. Sumabat
Updated: 12/6/26
"""

import os
import re
import sys
import json
import time
import glob
import shutil
import platform
import tarfile
import zipfile
import subprocess
import urllib.request

BASEHUGGER_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
CONFIG_PATH = os.path.join(BASEHUGGER_ROOT, 'basehugger_config.json')
DEFAULT_TOOLS_DIR = os.path.join(BASEHUGGER_ROOT, 'tools')
ENV_FILE = os.path.join(BASEHUGGER_ROOT, 'basehugger-3-11.yml')

# Versions used to build the published models' training data. Other Dorado
# versions can be requested with --dorado-version but may basecall differently.
DORADO_VERSION = '0.8.0'
DORADO_MODEL = 'dna_r10.4.1_e8.2_400bps_sup@v5.0.0'
DORADO_URL = 'https://cdn.oxfordnanoportal.com/software/analysis/dorado-{version}-{platform}.{ext}'
DORADO_RELEASES_API = 'https://api.github.com/repos/nanoporetech/dorado/releases?per_page=30'

# Paths used before `setup` existed (this lab's machines); kept as a fallback.
_LEGACY_DORADO = os.path.expanduser('~/dorado-0.8.0-linux-x64/bin/dorado')
_LEGACY_DORADO_MODEL = os.path.expanduser('~/dorado-0.8.0-linux-x64/models/' + DORADO_MODEL)


def log(message):
    print(f'Basehugger [Setup] - {message}', flush=True)


# ---------------------------------------------------------------------------
# Config file
# ---------------------------------------------------------------------------

def load_config():
    """Return the saved setup (dorado, dorado_model, conda_env, ...) or {} if setup has not run."""
    try:
        with open(CONFIG_PATH) as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return {}


def save_config(**values):
    config = load_config()
    config.update(values)
    config['updated'] = time.strftime('%Y-%m-%d %H:%M:%S')
    with open(CONFIG_PATH, 'w') as handle:
        json.dump(config, handle, indent=2)
    log(f'Saved {CONFIG_PATH}')
    return config


def dorado_defaults():
    """(dorado, dorado_model) that prepare uses when no flags are given."""
    config = load_config()
    return (config.get('dorado') or _LEGACY_DORADO,
            config.get('dorado_model') or _LEGACY_DORADO_MODEL)


# ---------------------------------------------------------------------------
# Conda environment
# ---------------------------------------------------------------------------

def env_name_from_file(env_file=ENV_FILE):
    with open(env_file) as handle:
        for line in handle:
            if line.startswith('name:'):
                return line.split(':', 1)[1].strip()
    raise ValueError(f'No "name:" line in {env_file}')


def find_conda():
    """Path to mamba/conda, or None. Prefers the conda that is currently active."""
    for candidate in (os.environ.get('MAMBA_EXE'), os.environ.get('CONDA_EXE'),
                      shutil.which('mamba'), shutil.which('conda')):
        if candidate and os.access(candidate, os.X_OK):
            return candidate
    return None


def conda_env_prefix(conda, name):
    """Folder of the named conda environment, or None if it does not exist."""
    result = subprocess.run([conda, 'env', 'list', '--json'], capture_output=True, text=True, check=True)
    for prefix in json.loads(result.stdout).get('envs', []):
        if os.path.basename(prefix) == name:
            return prefix
    return None


def env_python(prefix):
    for relative in ('bin/python', 'python.exe'):
        path = os.path.join(prefix, relative)
        if os.path.isfile(path):
            return path
    return None


def ensure_conda_env(name=None, prefix=None, env_file=ENV_FILE):
    """
    Create the basehugger conda environment unless it already exists.
    Returns the environment's folder.
    """
    if prefix:
        prefix = os.path.abspath(os.path.expanduser(prefix))
        if env_python(prefix):
            log(f'Conda environment already exists: {prefix}')
            return prefix
    name = name or env_name_from_file(env_file)
    conda = find_conda()
    if not conda:
        raise RuntimeError(
            'conda was not found. Install Miniconda (https://docs.conda.io/en/latest/miniconda.html), '
            'open a new terminal and run setup again, or create the environment yourself and pass --skip-env.')
    if not prefix:
        existing = conda_env_prefix(conda, name)
        if existing:
            log(f'Conda environment "{name}" already exists: {existing}')
            return existing
    target = ['-p', prefix] if prefix else ['-n', name]
    log(f'Creating conda environment {prefix or name} from {os.path.basename(env_file)} '
        '(several GB; this can take a while)')
    subprocess.run([conda, 'env', 'create', '-f', env_file, *target], check=True)
    created = prefix or conda_env_prefix(conda, name)
    if not created or not env_python(created):
        raise RuntimeError(f'conda finished but the environment {prefix or name} was not found')
    return created


# ---------------------------------------------------------------------------
# Dorado
# ---------------------------------------------------------------------------

def dorado_platform():
    """ONT's name for this machine's Dorado build."""
    system, machine = sys.platform, platform.machine().lower()
    if system.startswith('linux') and machine in ('x86_64', 'amd64'):
        return 'linux-x64', 'tar.gz'
    if system.startswith('linux') and machine in ('aarch64', 'arm64'):
        return 'linux-arm64', 'tar.gz'
    if system == 'darwin' and machine == 'arm64':
        return 'osx-arm64', 'zip'
    raise RuntimeError(
        f'No Dorado build for {system}/{machine}. Install Dorado yourself and run '
        '"basehugger.py setup --use-dorado /path/to/dorado".')


def latest_dorado_version():
    """Newest stable Dorado release number listed on GitHub."""
    request = urllib.request.Request(DORADO_RELEASES_API, headers={'Accept': 'application/vnd.github+json'})
    with urllib.request.urlopen(request, timeout=30) as response:
        releases = json.load(response)
    versions = []
    for release in releases:
        match = re.fullmatch(r'v?(\d+)\.(\d+)\.(\d+)', release.get('tag_name', ''))
        if match and not release.get('prerelease') and not release.get('draft'):
            versions.append(tuple(int(part) for part in match.groups()))
    if not versions:
        raise RuntimeError('Could not find a Dorado release on GitHub; pass --dorado-version X.Y.Z')
    return '.'.join(str(part) for part in max(versions))


def dorado_version(dorado):
    """Version string reported by a Dorado binary, or None if it does not run."""
    try:
        result = subprocess.run([dorado, '--version'], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    text = (result.stdout + result.stderr).strip()
    return text.splitlines()[-1] if result.returncode == 0 and text else None


def _download(url, destination):
    """Download url to destination with progress, via a .part file."""
    partial = destination + '.part'
    log(f'Downloading {url}')
    with urllib.request.urlopen(url, timeout=60) as response, open(partial, 'wb') as out:
        total = int(response.headers.get('Content-Length') or 0)
        done, next_report = 0, 0
        while True:
            block = response.read(8 * 1024 * 1024)
            if not block:
                break
            out.write(block)
            done += len(block)
            if total and done * 100 // total >= next_report:
                log(f'  {done / 1e9:.2f} / {total / 1e9:.2f} GB ({done * 100 // total}%)')
                next_report += 10
    if total and done != total:
        raise RuntimeError(f'Download incomplete: {done} of {total} bytes')
    os.replace(partial, destination)
    return destination


def _extract(archive, target_dir):
    """Unpack a .tar.gz or .zip, refusing entries that would land outside target_dir."""
    target = os.path.realpath(target_dir)

    def inside(name):
        path = os.path.realpath(os.path.join(target, name))
        return path == target or path.startswith(target + os.sep)

    if archive.endswith('.zip'):
        with zipfile.ZipFile(archive) as handle:
            bad = [name for name in handle.namelist() if not inside(name)]
            if bad:
                raise RuntimeError(f'Unsafe paths in {archive}: {bad[:3]}')
            handle.extractall(target_dir)
        return
    with tarfile.open(archive) as handle:
        try:
            handle.extractall(target_dir, filter='data')
        except TypeError:  # Python without tarfile extraction filters
            bad = [member.name for member in handle.getmembers()
                   if not inside(member.name) or (member.issym() and not inside(
                       os.path.join(os.path.dirname(member.name), member.linkname)))]
            if bad:
                raise RuntimeError(f'Unsafe paths in {archive}: {bad[:3]}')
            handle.extractall(target_dir)


def install_dorado(tools_dir, version=DORADO_VERSION, keep_archive=False):
    """Download and unpack Dorado into tools_dir; returns the dorado binary path."""
    plat, ext = dorado_platform()
    folder = os.path.join(tools_dir, f'dorado-{version}-{plat}')
    binary = os.path.join(folder, 'bin', 'dorado')
    if os.path.isfile(binary) and dorado_version(binary):
        log(f'Dorado {version} already installed: {binary}')
        return binary
    os.makedirs(tools_dir, exist_ok=True)
    archive = os.path.join(tools_dir, f'dorado-{version}-{plat}.{ext}')
    if not os.path.isfile(archive):
        _download(DORADO_URL.format(version=version, platform=plat, ext=ext), archive)
    log(f'Unpacking {os.path.basename(archive)}')
    _extract(archive, tools_dir)
    if not os.path.isfile(binary):
        raise RuntimeError(f'Unpacked archive did not contain {binary}')
    os.chmod(binary, 0o755)  # zip archives drop the executable bit
    if not keep_archive:
        os.remove(archive)
        log('Removed the downloaded archive')
    return binary


def find_model(dorado, model_name, models_dir):
    """An existing copy of the model: in models_dir or in the Dorado install's models/ folder."""
    candidates = [os.path.join(models_dir, model_name)]
    install_root = os.path.dirname(os.path.dirname(os.path.abspath(dorado)))
    candidates.append(os.path.join(install_root, 'models', model_name))
    for path in candidates:
        if os.path.isdir(path) and os.listdir(path):
            return path
    return None


def download_model(dorado, model_name, models_dir):
    """Fetch a basecalling model with Dorado's own downloader; returns its folder."""
    existing = find_model(dorado, model_name, models_dir)
    if existing:
        log(f'Model already available: {existing}')
        return existing
    os.makedirs(models_dir, exist_ok=True)
    log(f'Downloading model {model_name} into {models_dir}')
    subprocess.run([dorado, 'download', '--model', model_name, '--models-directory', models_dir], check=True)
    path = os.path.join(models_dir, model_name)
    if not os.path.isdir(path):
        raise RuntimeError(f'Dorado did not create {path}')
    return path


def setup_dorado(use_dorado=None, version=DORADO_VERSION, model_name=DORADO_MODEL,
                 tools_dir=DEFAULT_TOOLS_DIR, keep_archive=False):
    """Install or register Dorado and its model; returns {dorado, dorado_model, dorado_version}."""
    tools_dir = os.path.abspath(os.path.expanduser(tools_dir))
    if use_dorado:
        dorado = os.path.abspath(os.path.expanduser(use_dorado))
        if not os.path.isfile(dorado):
            raise FileNotFoundError(f'Dorado not found: {dorado}')
        log(f'Using existing Dorado: {dorado}')
    else:
        if version == 'latest':
            version = latest_dorado_version()
            log(f'Latest Dorado release: {version}')
        dorado = install_dorado(tools_dir, version=version, keep_archive=keep_archive)
    found = dorado_version(dorado)
    if not found:
        raise RuntimeError(f'{dorado} did not run (dorado --version failed)')
    log(f'Dorado version {found}')
    if found.split('+')[0] != DORADO_VERSION:
        log(f'WARNING: the published models were trained on Dorado {DORADO_VERSION} basecalls. '
            f'Dorado {found} may call reads differently, which can change results.')
    model = download_model(dorado, model_name, os.path.join(tools_dir, 'dorado_models'))
    return {'dorado': dorado, 'dorado_model': model, 'dorado_version': found}


# ---------------------------------------------------------------------------
# Whole setup
# ---------------------------------------------------------------------------

def run_setup(use_dorado=None, dorado_version_wanted=DORADO_VERSION, model_name=DORADO_MODEL,
              tools_dir=DEFAULT_TOOLS_DIR, keep_archive=False, skip_env=False, skip_dorado=False,
              env_name=None, env_prefix=None):
    """Create the conda env and install Dorado; returns the env's Python (or None)."""
    python = None
    if not skip_env:
        prefix = ensure_conda_env(name=env_name, prefix=env_prefix)
        python = env_python(prefix)
        save_config(conda_env=prefix)
    if not skip_dorado:
        save_config(**setup_dorado(use_dorado, dorado_version_wanted, model_name, tools_dir, keep_archive))
    return python


def activation_hint():
    config = load_config()
    env = config.get('conda_env')
    if not env:
        return None
    default_env = os.path.join(os.path.dirname(os.path.dirname(env)), 'envs', os.path.basename(env))
    target = os.path.basename(env) if os.path.normpath(env) == os.path.normpath(default_env) else env
    return f'conda activate {target}'


# ---------------------------------------------------------------------------
# Installation check
# ---------------------------------------------------------------------------

def check_installation():
    """Print what basehugger needs and whether it is available. Returns True if all required parts are."""
    config = load_config()
    env_bin = os.path.dirname(sys.executable)
    rows = []

    def add(name, ok, detail, required=True):
        rows.append((name, ok, detail, required))

    add('Python', sys.version_info >= (3, 9), f'{platform.python_version()} ({sys.executable})')
    dorado = config.get('dorado')
    version = dorado_version(dorado) if dorado and os.path.isfile(dorado) else None
    add('Dorado', bool(version), f'{version} ({dorado})' if version else
        (f'not runnable: {dorado}' if dorado else 'not set up: run "basehugger.py setup"'))
    model = config.get('dorado_model')
    add('Dorado model', bool(model and os.path.isdir(model)), model or 'not set up')
    for tool in ('remora', 'pod5', 'minimap2', 'samtools'):
        path = os.path.join(env_bin, tool)
        path = path if os.access(path, os.X_OK) else shutil.which(tool)
        add(tool, bool(path), path or f'not found in {env_bin} or on PATH')
    for module in ('numpy', 'pandas', 'pysam', 'Bio', 'remora'):
        try:
            __import__(module)
            add(f'python: {module}', True, 'importable')
        except ImportError:
            add(f'python: {module}', False, 'not installed in this Python environment')
    try:
        import torch
        cuda = torch.cuda.is_available()
        add('PyTorch', True, f'{torch.__version__}, GPU: '
            f'{torch.cuda.get_device_name(0) if cuda else "none (inference will use the CPU)"}')
    except ImportError:
        add('PyTorch', False, 'not installed in this Python environment')
    kmer = os.path.join(BASEHUGGER_ROOT, 'kmers', '9mer_10.4.1.csv')
    add('k-mer table', os.path.isfile(kmer), kmer)
    models = sorted(glob.glob(os.path.join(BASEHUGGER_ROOT, 'bh_models', '*', '*', 'best_model_checkpoint.pth')))
    add('Published models', len(models) > 0, f'{len(models)} in bh_models/', required=False)

    print()
    for name, ok, detail, required in rows:
        mark = 'OK ' if ok else ('MISSING' if required else '-- ')
        print(f'  {mark:8} {name:17} {detail}')
    print()
    all_ok = all(ok for _, ok, _, required in rows if required)
    log('Everything needed is available.' if all_ok else 'Some parts are missing (see above).')
    return all_ok
