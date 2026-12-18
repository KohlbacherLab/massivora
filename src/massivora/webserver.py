"""
`massivora webview`: browse a project's job database and results in a browser.

The server only reads. It opens the SQLite job database read-only, reads
coupling scores from the msv shards (or, for pairs of the older pipeline, from
their zarr stores) and J blocks from the J shards, and never writes any of them, so it is safe to run beside a live
project or on a copy of one.

Layout of the module:

- `load_webview_config()` resolves the project config, rebasing every project
  path onto a working directory when the results were copied elsewhere.
- `ProjectStore` holds the read-only queries: progress, finished jobs, search,
  loading a pair's coupling matrix into a `WebviewAnalyzer` and its J record
  (`utils.JRecord`). Finished jobs
  and the search work on a `Listing` of each job table held in memory, since
  the database has no index for them; `ProteinIndex` matches search words
  loosely.
- `create_app()` builds the Dash app on a store; `serve()` is what the CLI runs.

The analysis behind the pair views lives in `massivora.analyzer.WebviewAnalyzer`.

Every page has its own URL, and the URL holds the page's state, so any view
can be bookmarked, shared or reached with the browser's back button:

    /status                              progress of both stages (also /)
    /jobs/couplings, /jobs/alignments    finished jobs
                                         ?status=FAILED&sort=pcontact&dir=asc&page=2&size=100
                                         &pcontact=0.5&beffl=0.3&confident=1&hits=1
                                         (the last four filter couplings: minimum P contact,
                                         minimum Beff/L, confident rows, high precision hits)

The finished-jobs pages remember, per browser tab, the query each kind was last
viewed with and how far down it was scrolled: the sidebar link and the tabs
lead back to that view.
    /search?q=P0A7L0+P0A7K2              jobs by name or protein ID (loosely: ?q=ScoA finds SCOA_HELPY)
    /pair                                open a pair by name or protein IDs (?show=j for J)
    /pair/<job name>                     coupling matrix  ?view=inter|full&scale=raw|norm
    /pair/<job name>/j                   J matrix of a residue pair  ?i=A12&j=B7

Pair pages and search results are kept, once drawn, in an in-memory
Flask-Caching cache keyed by the URL and the pair's database row, or by the
search words and the listings' read time (`pair_page` and `search_results` in
`create_app`). The status page counts from the listings too.

The pages use Bootstrap and Font Awesome, which the browser loads from their
CDNs (`dash_bootstrap_components.themes` / `.icons`).
"""
import difflib
import functools
import hashlib
import logging
import math
import os
import re
import sqlite3
import threading
import time
import urllib.parse
from collections import OrderedDict, namedtuple
from contextlib import closing

import numpy as np
import pandas as pd
import zarr

from massivora.analyzer import (DegenerateCouplingsError, WebviewAnalyzer, decode_alignment_row,
                                j_block_norm)
from massivora.config import (SYSTEM_CONFIG_HOME, _deep_merge, _normalize_config_path,
                              load_yaml_with_comments)
from massivora.db import STATUS, get_hashed_file_path, get_table_names, quote_identifier
from massivora.utils import JRecord, j_shard_prefix, read_score_record, shard_path

logger = logging.getLogger(__name__)

#: Statuses a job ends in; the finished share counts these.
TERMINAL = ('DONE', 'FAILED', 'SKIPPED')

#: How each status is shown: (status value, label, Font Awesome icon, Bootstrap
#: colour of the icon). A status colour never appears without its icon and label.
STATUS_ROWS = (
    (STATUS['DONE'], 'Done', 'fa-solid fa-circle-check', 'success'),
    (STATUS['RUNNING'], 'Running', 'fa-solid fa-play', 'primary'),
    (STATUS['NOOPT'], 'Waiting to be claimed', 'fa-solid fa-hourglass-half', 'secondary'),
    (STATUS['PENDING'], 'Failed once, will retry', 'fa-solid fa-rotate-right', 'warning'),
    (STATUS['RETRYING'], 'Failed twice, will retry', 'fa-solid fa-rotate-right', 'warning'),
    (STATUS['FAILED'], 'Failed', 'fa-solid fa-circle-xmark', 'danger'),
    (STATUS['SKIPPED'], 'Skipped', 'fa-solid fa-forward', 'secondary'),
    (None, 'Not started', 'fa-regular fa-circle', 'secondary'),
)
STATUS_NAMES = {value: label for value, label, _, _ in STATUS_ROWS}

#: Columns shown for each kind of job: (column, header, format). Columns a
#: database does not have (older schemas) are left out.
COUPLE_COLUMNS = (
    ('name', 'Pair', 'text'),
    ('pid1', 'Protein A', 'text'),
    ('pid2', 'Protein B', 'text'),
    ('length', 'L', 'int'),
    ('number', 'B', 'int'),
    ('effnumber', 'Beff', 'int'),
    ('neffoverL', 'Beff/L', 'f3'),
    ('pcontact', 'P contact', 'f4'),
    ('log_lr_raw', 'Raw loglr', 'f2'),
    ('confidence_flag', 'Confident', 'bool'),
    ('high_precision_hit', 'High Precision Hit', 'bool'),
)
#: Header of each couplings column, for the pages that show one pair
COUPLE_TITLES = {col: title for col, title, _ in COUPLE_COLUMNS}
ALIGN_COLUMNS = (
    ('pid', 'Protein', 'text'),
    ('length', 'Length', 'int'),
    ('align_nseqs', 'Sequences', 'int'),
    ('filtered_nseqs', 'After filtering', 'int'),
)

#: Largest heatmap side sent to the browser; bigger matrices are max-pooled.
HEATMAP_MAX_CELLS = 400
#: The strongest residue pairs of a coupling matrix get most of its colour
#: scale: the top HEATMAP_TOP_PAIRS span the darker HEATMAP_TOP_SHARE of it and
#: every other pair the lighter rest, so the top pairs can be told apart.
HEATMAP_TOP_PAIRS = 5
HEATMAP_TOP_SHARE = 0.8
#: Rendered pair pages and search results kept in memory. A coupling matrix
#: page is about 0.7 MB (its heatmap), a J matrix page a tenth of that, a search
#: up to 1 MB (500 rows a kind).
PAGE_CACHE_SIZE = 200
#: Most rows a search lists per kind
SEARCH_LIMIT = 500
#: Most tokens one search may carry
SEARCH_MAX_TOKENS = 200
#: Most proteins one loosely matched search word may stand for
FUZZY_LIMIT = 50
#: How alike (0-1, `difflib`) a word and a protein ID must be to match as similar:
#: one letter wrong or two swapped in a four-letter gene name is 0.75.
FUZZY_SIMILARITY = 0.75

#: A job table's listing (see `Listing`) is read again in the background when
#: the database has changed and the listing is older than this many seconds.
LISTING_MAX_AGE = 60
#: Sort orders kept per listing; each is 4 bytes a row.
LISTING_ORDERS = 8
#: Rows read from the database at a time while building a listing
LISTING_CHUNK = 100_000
#: Text columns a listing holds as codes into its vocabulary of protein IDs, which
#: sort like the text; the search looks the proteins up there.
CODED_COLUMNS = ('pid', 'pid1', 'pid2')


# -- configuration -------------------------------------------------------------

def _rebase(path, old_root, new_root):
    """Move a configured path onto the working directory.

    Relative paths are taken from `new_root`. An absolute path under the
    configured project path keeps its place relative to it. Any other absolute
    path that does not exist on this machine is looked for by its base name in
    `new_root`; failing that it is returned unchanged.
    """
    if not path:
        return path
    path = os.fspath(path)
    if not os.path.isabs(path):
        return os.path.join(new_root, path)
    if old_root and os.path.normpath(old_root) != os.path.normpath(new_root):
        try:
            rel = os.path.relpath(path, old_root)
        except ValueError:          # another drive (Windows)
            rel = None
        if rel is not None and rel != '..' and not rel.startswith('..' + os.sep):
            return os.path.normpath(os.path.join(new_root, rel))
    if not os.path.exists(path):
        candidate = os.path.join(new_root, os.path.basename(path))
        if os.path.exists(candidate):
            return candidate
    return path


def load_webview_config(project_config, workdir=None, system_config=None):
    """
    Load a project config for viewing, on this machine.

    Parameters
    ----------
    `project_config` — str
        Path to the project config YAML
    `workdir` — str (optional)
        The project directory here. Given when the results were copied from
        the machine that computed them; replaces `project.project_path`.
        Without it, the configured project path is used if it exists, and
        the directory of the config file otherwise (`massivora new` writes
        the config into the project directory).
    `system_config` — str (optional)
        System config to merge under the project config. Defaults to
        `~/.massivora.yml` if present; unlike the run commands, it is not
        created when missing.

    Returns
    -------
    `dict`
        The merged config, with `project.project_path`, `database.filename`
        and `paths.*` pointing at this machine's copy
    """
    project_cfg = load_yaml_with_comments(project_config)
    if system_config is not None:
        system_cfg = load_yaml_with_comments(system_config)
    elif os.path.exists(SYSTEM_CONFIG_HOME):
        system_cfg = load_yaml_with_comments(SYSTEM_CONFIG_HOME)
    else:
        system_cfg = {}
    cfg = _deep_merge(system_cfg, project_cfg)
    project = dict(cfg.get('project') or {})
    configured = project.get('project_path')
    config_dir = os.path.dirname(_normalize_config_path(project_config))

    if workdir is not None:
        root = os.path.abspath(os.path.expanduser(os.fspath(workdir)))
        if not os.path.isdir(root):
            raise FileNotFoundError(f"Working directory {root} does not exist")
    elif configured and os.path.isdir(configured):
        root = os.path.abspath(configured)
    else:
        root = config_dir
        logger.warning(f"Project path {configured!r} does not exist here; reading the project "
                       f"from the config's directory {root} (pass --workdir to choose another)")
    project['project_path'] = root
    cfg['project'] = project

    database = dict(cfg.get('database') or {})
    database['filename'] = _rebase(database.get('filename', 'job_db.sqlite3'), configured, root)
    cfg['database'] = database

    paths = dict(cfg.get('paths') or {})
    for key, default in (('monomers', 'msa'), ('couplings', 'ecs')):
        paths[key] = _rebase(paths.get(key) or default, configured, root)
    cfg['paths'] = paths
    return cfg


# -- data access ---------------------------------------------------------------

class PairNotAvailable(LookupError):
    """A pair exists in the database but has no stored score to show."""


class JNotAvailable(LookupError):
    """A pair has no J record to read here; the message says why."""


def _float_array(values, dtype):
    """A column read from SQLite as floats: NaN for NULL and for anything not a number."""
    try:
        return np.asarray(values, dtype=dtype)
    except (TypeError, ValueError):
        return pd.to_numeric(pd.Series(values, dtype=object), errors='coerce').to_numpy(dtype=dtype)


class Listing(object):
    """
    Every row of one job table, in the columns the finished-jobs pages and the
    search filter and sort on, held in numpy arrays.

    The job database has no index on these columns, and the viewer opens it
    read-only, so it cannot add one: each listing query was a full scan of the
    database file. For a whole proteome (1.2M pairs, a 222 MB database) on a
    USB disk, that was 3-4 s for a page whenever the file was not in memory,
    and as long again for any page deep in the list, which SQLite sorts to
    reach. Here a listing is a few array operations, and only the rows on
    show are read from the database, by id.

    Numbers are floats, NaN for NULL (float32 for counts and flags). Protein
    IDs (`CODED_COLUMNS`) are int32 codes into `vocabulary`, which is sorted,
    so the codes sort like the IDs; -1 is NULL. Other text columns (the pair
    name) are held as each row's place in their order, which SQLite gives
    from the column's index: `Rank` reads them, else the first sort on one
    does. Rows are kept in id order.

    Parameters
    ----------
    `conn` — sqlite3.Connection
    `table` — str
    `columns` — list of str
        Columns to hold, which the table has
    `formats` — dict
        Column -> format of `COUPLE_COLUMNS` / `ALIGN_COLUMNS` ('text', 'int',
        'bool', ...)
    `expressions` — dict (optional)
        Column name -> SQL expression, for columns computed from the table
        (`concatenated`: `file_hash IS NOT NULL`); listed in `columns` too
    `signature`
        What the database files looked like before reading (`ProjectStore`
        compares it to tell whether they changed since)
    `connect` — callable
        Opens a connection, to rank the text columns later
    `reading` — threading.Lock (optional)
        Held while ranking, so that it does not read beside another scan
    """

    def __init__(self, conn, table, columns, formats, expressions=None, signature=None,
                 connect=None, reading=None):
        expressions = expressions or {}
        self.table = table
        self.signature = signature
        self.built_at = time.time()
        coded = [c for c in columns if c in CODED_COLUMNS]
        numeric = [c for c in columns if c not in coded and formats.get(c) != 'text']
        ranked = [c for c in columns if c not in coded and c not in numeric]
        dtypes = {c: np.float32 if formats.get(c) in ('int', 'bool') else np.float64 for c in numeric}
        names = ', '.join(f"({expressions[c]}) AS {quote_identifier(c)}" if c in expressions
                          else quote_identifier(c) for c in ['id'] + numeric + coded)
        cursor = conn.execute(f"SELECT {names} FROM {quote_identifier(table)} ORDER BY id")
        ids, parts, vocab = [], {c: [] for c in numeric + coded}, {}
        while True:
            chunk = cursor.fetchmany(LISTING_CHUNK)
            if not chunk:
                break
            values = list(zip(*chunk))
            ids.append(np.asarray(values[0], dtype=np.int64))
            for c, column in zip(numeric, values[1:]):
                parts[c].append(_float_array(column, dtypes[c]))
            for c, column in zip(coded, values[1 + len(numeric):]):
                local, uniques = pd.factorize(np.asarray(column, dtype=object))
                # the trailing -1 sends NULL (local code -1) to -1
                lut = np.array([vocab.setdefault(u, len(vocab)) for u in uniques] + [-1], dtype=np.int32)
                parts[c].append(lut[local])
        # renumber the codes in the order of the IDs
        self.vocabulary = sorted(vocab)
        remap = np.full(len(vocab) + 1, -1, dtype=np.int32)
        remap[[vocab[p] for p in self.vocabulary]] = np.arange(len(vocab), dtype=np.int32)
        self.ids = np.concatenate(ids) if ids else np.empty(0, dtype=np.int64)
        self.columns = {}
        for c in numeric:
            self.columns[c] = np.concatenate(parts[c]) if ids else np.empty(0, dtype=dtypes[c])
        for c in coded:
            self.columns[c] = remap[np.concatenate(parts[c])] if ids else np.empty(0, dtype=np.int32)
        self._code_of = {p: i for i, p in enumerate(self.vocabulary)}
        self._text = ranked
        self._ranks = {}
        self._connect = connect
        self._reading = reading if reading is not None else threading.Lock()
        self._rank_lock = threading.Lock()
        self._orders = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self):
        return int(self.ids.size)

    def Codes(self, pids):
        """Codes of the protein IDs in `pids` that this listing holds."""
        return np.array([self._code_of[p] for p in pids if p in self._code_of], dtype=np.int32)

    def Positions(self, ids):
        """Positions of the rows with these ids; ids not held are left out."""
        ids = np.asarray(ids, dtype=np.int64)
        if not ids.size or not self.ids.size:
            return np.empty(0, dtype=np.int64)
        at = np.minimum(np.searchsorted(self.ids, ids), self.ids.size - 1)
        return at[self.ids[at] == ids]

    def Rank(self):
        """Rank the text columns now rather than on the first sort by them."""
        for col in self._text:
            self._rank(col)

    def _rank(self, col):
        with self._rank_lock:
            if col not in self._ranks:
                with self._reading, closing(self._connect()) as conn:
                    self._ranks[col] = self._read_rank(conn, col)
            return self._ranks[col]

    def _read_rank(self, conn, col):
        """Each row's place when sorted on text column `col`; -1 for NULL."""
        q, t = quote_identifier(col), quote_identifier(self.table)
        ordered = np.fromiter((row[0] for row in conn.execute(
            f"SELECT id FROM {t} WHERE {q} IS NOT NULL ORDER BY {q}, id")), dtype=np.int64)
        rank = np.full(self.ids.size, -1, dtype=np.int64)
        at = self.Positions(ordered)        # rows added since the columns were read are left out
        rank[at] = np.arange(at.size)
        return rank

    def Order(self, col, descending=False):
        """
        Row positions in the order of `ORDER BY col IS NULL, col [DESC], id`:
        NULL last either way, ties by id. The last `LISTING_ORDERS` orders are
        kept.
        """
        key = (col, bool(descending))
        with self._lock:
            if key in self._orders:
                self._orders.move_to_end(key)
                return self._orders[key]
        values = self.columns[col] if col in self.columns else self._rank(col)
        if values.dtype.kind == 'f':
            null = np.isnan(values)
            values = np.where(null, 0, values)
        else:
            null = values < 0
        if descending:
            values = -values
        # lexsort is stable and the rows are in id order, so ties stay in id order
        order = np.lexsort((values, null)).astype(np.int32)
        with self._lock:
            self._orders[key] = order
            while len(self._orders) > LISTING_ORDERS:
                self._orders.popitem(last=False)
        return order

    def Select(self, mask, col, descending=False):
        """Positions of the rows where `mask` is set, sorted as `Order` does."""
        order = self.Order(col, descending)
        return order[mask[order]]


def _edits(a, b):
    """Edits from `a` to `b`: letters added, removed or changed, or two neighbours swapped."""
    prev2, prev = None, list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        row = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            row[j] = min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                row[j] = min(row[j], prev2[j - 2] + 1)
        prev2, prev = prev, row
    return prev[-1]


#: A search word and the protein IDs it was taken for (see `ProteinIndex.Resolve`)
Match = namedtuple('Match', 'token pids how total')


class ProteinIndex(object):
    """
    The protein IDs of a project, for matching search words loosely.

    `Resolve` tries, in turn: the exact ID; the ID in any case; the UniProt
    entry name without its species, so `ScoA` finds `SCOA_HELPY` and
    `O25952` finds `O25952_HELPY`; IDs starting with the word; IDs containing
    it; and IDs spelled alike: those `difflib` finds close, and of them the
    fewest edits away. The first of these that matches anything is the answer.
    """

    def __init__(self, pids):
        self.pids = sorted(set(pids))
        self._exact = set(self.pids)
        self._upper = {}
        self._stems = {}
        for p in self.pids:
            self._upper.setdefault(p.upper(), []).append(p)
            if '_' in p:
                self._stems.setdefault(p.rsplit('_', 1)[0].upper(), []).append(p)
        self._keys = [(p.upper(), p) for p in self.pids]
        # spelled-alike candidates: entry names without the species, other IDs whole
        self._alike = {}
        for p in self.pids:
            self._alike.setdefault(p.rsplit('_', 1)[0].upper() if '_' in p else p.upper(), []).append(p)

    def __contains__(self, pid):
        return pid in self._exact

    def Resolve(self, token, similar=True, limit=FUZZY_LIMIT):
        """
        The proteins a search word stands for.

        Returns
        -------
        `Match`
            `pids` (sorted, at most `limit`), `how` ('exact', 'case',
            'entry', 'prefix', 'contains', 'similar', or None when nothing
            matched) and `total`, the number before `limit`
        """
        word = token.upper()
        if token in self._exact:
            found, how = [token], 'exact'
        elif word in self._upper:
            found, how = self._upper[word], 'case'
        elif word in self._stems:
            found, how = self._stems[word], 'entry'
        else:
            found, how = [], None
            if len(word) >= 2:
                found, how = [p for k, p in self._keys if k.startswith(word)], 'prefix'
            if not found and len(word) >= 3:
                found, how = [p for k, p in self._keys if word in k], 'contains'
            if not found and similar and len(word) >= 3:
                alike = difflib.get_close_matches(word, self._alike, n=FUZZY_LIMIT, cutoff=FUZZY_SIMILARITY)
                if alike:
                    edits = {key: _edits(word, key) for key in alike}
                    fewest = min(edits.values())
                    found = sorted(p for key in alike if edits[key] == fewest for p in self._alike[key])
                    how = 'similar'
            if not found:
                how = None
        return Match(token, sorted(found)[:limit], how, len(found))


class _ListingSlot(object):
    """The current `Listing` of one table, and the lock held while one is read."""

    def __init__(self):
        self.listing = None
        self.lock = threading.Lock()
        self.thread = None


class ProjectStore(object):
    """Read-only access to one project's job database and stored results.

    Every query opens its own connection, so one store serves the threads of
    the web server. Only SQLite databases are read: the rest of massivora
    builds its queries for SQLite too.

    The finished-jobs pages and the search list jobs from an in-memory
    `Listing` of each table, read again in the background at most every
    `listing_max_age` seconds while the database changes.
    """

    def __init__(self, cfg, listing_max_age=LISTING_MAX_AGE):
        self.cfg = cfg
        db_cfg = cfg.get('database') or {}
        backend = str(db_cfg.get('backend', 'sqlite')).lower()
        if backend != 'sqlite':
            raise ValueError(f"massivora webview reads SQLite job databases, not {backend}")
        self.project_path = cfg['project']['project_path']
        filename = db_cfg.get('filename', 'job_db.sqlite3')
        self.db_path = filename if os.path.isabs(filename) else os.path.join(self.project_path, filename)
        if not os.path.isfile(self.db_path):
            raise FileNotFoundError(
                f"Job database {self.db_path} not found; pass --workdir if the project was copied")
        tables = get_table_names(cfg)
        self.align_table = tables['alignments']
        self.couple_table = tables['couplings']
        paths = cfg.get('paths') or {}
        self.monomers_dir = os.path.join(self.project_path, paths.get('monomers', 'msa'))
        self.couplings_dir = os.path.join(self.project_path, paths.get('couplings', 'ecs'))
        self.method = str((cfg.get('couple') or {}).get('method', 'plm'))
        self.name = (cfg.get('project') or {}).get('name') or os.path.basename(self.project_path)
        self.j_prefix = j_shard_prefix(self.couple_table)
        self._j_records = OrderedDict()
        self._j_lock = threading.Lock()
        self._columns = {}
        self._lock = threading.Lock()
        self.listing_max_age = listing_max_age
        self._slots = {'couplings': _ListingSlot(), 'alignments': _ListingSlot()}
        # one listing read at a time: two scans of a file on a spinning disk
        # make it seek between them, and each then takes many times as long
        self._reading = threading.Lock()
        self._proteins = None
        self.LoadPair = functools.lru_cache(maxsize=8)(self._load_pair)
        self.QuerySequence = functools.lru_cache(maxsize=256)(self._query_sequence)

    # -- connections ----------------------------------------------------------
    def connect(self):
        """A read-only connection; rows come back as `sqlite3.Row`."""
        quoted = urllib.parse.quote(os.path.abspath(self.db_path))
        try:
            conn = sqlite3.connect(f"file:{quoted}?mode=ro", uri=True, timeout=30,
                                   check_same_thread=False)
            conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchall()
        except sqlite3.OperationalError as e:
            # A WAL database in a directory this user cannot write cannot be
            # opened read-only; it can still be read as an immutable file.
            logger.warning(f"Opening {self.db_path} read-only failed ({e}); reading it as immutable")
            conn = sqlite3.connect(f"file:{quoted}?immutable=1", uri=True, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def Columns(self, table):
        """Column names of `table`, or an empty set if it does not exist."""
        with self._lock:
            if table in self._columns:
                return self._columns[table]
        with closing(self.connect()) as conn:
            cols = {row[1] for row in conn.execute(f"PRAGMA table_info({quote_identifier(table)})")}
        with self._lock:
            self._columns[table] = cols
        return cols

    def _select_list(self, table, wanted):
        cols = self.Columns(table)
        return ', '.join(quote_identifier(c) if c in cols else f"NULL AS {quote_identifier(c)}"
                         for c in wanted)

    def _rows(self, table, wanted, ids):
        """The rows with these ids, in that order, as dicts of the `wanted` columns."""
        ids = [int(i) for i in ids]
        found = {}
        with closing(self.connect()) as conn:
            for start in range(0, len(ids), 500):
                part = ids[start:start + 500]
                for row in conn.execute(
                        f"SELECT {self._select_list(table, wanted)} FROM {quote_identifier(table)} "
                        f"WHERE id IN ({', '.join('?' * len(part))})", part):
                    found[row['id']] = dict(row)
        return [found[i] for i in ids if i in found]

    # -- listings -------------------------------------------------------------
    def _db_signature(self):
        """Modification time and size of the database file and its WAL."""
        signature = []
        for path in (self.db_path, self.db_path + '-wal'):
            try:
                st = os.stat(path)
                signature.append((st.st_mtime_ns, st.st_size))
            except OSError:
                signature.append(None)
        return tuple(signature)

    def _read_listing(self, kind):
        table, spec = self._kind(kind)
        cols = self.Columns(table)
        if not cols:
            return None
        formats = dict({'status': 'int', 'concatenated': 'bool'}, **{c: fmt for c, _, fmt in spec})
        wanted = [c for c in ['status'] + [c for c, _, _ in spec] if c in cols]
        # the status page counts the pairs with a concatenated alignment
        expressions = {'concatenated': 'file_hash IS NOT NULL'} if 'file_hash' in cols else {}
        with self._reading:
            signature = self._db_signature()
            started = time.perf_counter()
            with closing(self.connect()) as conn:
                listing = Listing(conn, table, wanted + list(expressions), formats, expressions, signature,
                                  connect=self.connect, reading=self._reading)
        logger.info(f"Listed {len(listing):,} rows of {table} in {time.perf_counter() - started:.1f} s")
        # The pair names are ranked from their index, another 50 MB, seconds to
        # read on a cold USB disk: after the listing is in use, not before.
        threading.Thread(target=listing.Rank, daemon=True, name=f"massivora-webview-rank-{kind}").start()
        return listing

    def _reread_listing(self, kind, slot):
        """Read a listing again; runs in its own thread, holding `slot.lock`."""
        try:
            slot.listing = self._read_listing(kind)
        except Exception:
            logger.exception(f"Cannot read the {kind} listing again; keeping the one from before")
        finally:
            slot.lock.release()

    def Listing(self, kind, fresh=False):
        """
        The in-memory `Listing` of the jobs of `kind`, or None if the
        database has no such table.

        The first call reads it, and calls meanwhile wait for that. Once the
        database has changed and the listing is older than `listing_max_age`,
        it is read again in a thread. Until the new one is ready the one at
        hand is handed out, unless `fresh` is set: then the call waits for it
        (the status page, whose counts should be no older than that).
        """
        slot = self._slots[kind]
        listing = slot.listing
        if listing is None:
            with slot.lock:
                if slot.listing is None:
                    slot.listing = self._read_listing(kind)
                return slot.listing
        stale = (time.time() - listing.built_at >= self.listing_max_age
                 and self._db_signature() != listing.signature)
        if stale and slot.lock.acquire(blocking=False):
            slot.thread = threading.Thread(target=self._reread_listing, args=(kind, slot), daemon=True,
                                           name=f"massivora-webview-{kind}")
            slot.thread.start()
        if stale and fresh and slot.thread is not None:
            slot.thread.join()
            return slot.listing
        return listing

    def ReadListings(self):
        """Read both listings now (`serve` runs this in a thread at start)."""
        for kind in ('alignments', 'couplings'):         # the short one first
            try:
                self.Listing(kind)
            except Exception:
                logger.exception(f"Cannot list the {kind} jobs")

    def ListedAt(self, kind):
        """When the listing of `kind` now handed out was read (seconds since the epoch), or None."""
        listing = self._slots[kind].listing
        return None if listing is None else listing.built_at

    # -- progress -------------------------------------------------------------
    def Progress(self):
        """
        Job counts per status for both stages, from the listings, read again
        first if the database has changed since and they are older than
        `listing_max_age`.

        Returns
        -------
        `dict`
            `alignments` and `couplings`, each `None` (no such table) or a dict
            with `counts` (status -> rows; None for no status), `total`,
            `finished` (DONE, FAILED or SKIPPED) and `done`; `couplings` also
            has `concatenated` (rows with a concatenated alignment, i.e.
            `file_hash` set) when the column exists. `running` lists the
            claims held per job id, as the database has them now for the jobs
            counted as running. `counted_at` is when the counts were read.
        """
        out = {'alignments': None, 'couplings': None, 'running': [], 'counted_at': None}
        for kind in ('alignments', 'couplings'):
            listing = self.Listing(kind, fresh=True)
            if listing is None or 'status' not in listing.columns:
                continue
            status = listing.columns['status']
            unset = np.isnan(status)
            values, numbers = np.unique(status[~unset], return_counts=True)
            counts = {int(v): int(n) for v, n in zip(values, numbers)}
            if unset.any():
                counts[None] = int(unset.sum())
            stage = {
                'counts': counts,
                'total': len(listing),
                'finished': sum(counts.get(STATUS[s], 0) for s in TERMINAL),
                'done': counts.get(STATUS['DONE'], 0),
            }
            if 'concatenated' in listing.columns:
                stage['concatenated'] = int(np.nansum(listing.columns['concatenated']))
            out[kind] = stage
            out['counted_at'] = min(out['counted_at'] or listing.built_at, listing.built_at)
            table = self._kind(kind)[0]
            if {'job_id', 'claimed_at'} <= self.Columns(table):
                claims = {}
                for row in self._rows(table, ['id', 'job_id', 'claimed_at'],
                                      listing.ids[status == STATUS['RUNNING']]):
                    n, oldest = claims.get(row['job_id'], (0, None))
                    at = row['claimed_at']
                    claims[row['job_id']] = (n + 1, at if oldest is None or (at is not None and at < oldest)
                                             else oldest)
                for job_id, (n, oldest) in sorted(claims.items(), key=lambda c: (-c[1][0], str(c[0])))[:50]:
                    out['running'].append({'stage': kind, 'job_id': job_id, 'running': n,
                                           'oldest_claim': oldest})
        return out

    # -- listings -------------------------------------------------------------
    def ShownColumns(self, kind):
        """(column, header, format) of `kind` ('couplings' or 'alignments') that exist."""
        table, spec = self._kind(kind)
        cols = self.Columns(table)
        return [c for c in spec if c[0] in cols]

    def _kind(self, kind):
        if kind == 'couplings':
            return self.couple_table, COUPLE_COLUMNS
        if kind == 'alignments':
            return self.align_table, ALIGN_COLUMNS
        raise ValueError(f"kind must be 'couplings' or 'alignments', not {kind!r}")

    def DefaultSort(self, kind):
        cols = self.Columns(self._kind(kind)[0])
        if kind == 'couplings' and 'log_lr_raw' in cols:
            return 'log_lr_raw', 'desc'
        return ('name', 'asc') if kind == 'couplings' else ('pid', 'asc')

    def Jobs(self, kind, status='DONE', page=0, page_size=50, sort_col=None, sort_dir='desc',
             hits_only=False, min_pcontact=None, min_neffoverL=None, confident_only=False):
        """
        One page of jobs in one status.

        Parameters
        ----------
        `kind` — str
            'couplings' or 'alignments'
        `status` — str
            A key of `STATUS` (default DONE)
        `page`, `page_size` — int
            0-based page and its size
        `sort_col`, `sort_dir`
            A shown column and 'asc' / 'desc'; anything else falls back to
            `DefaultSort`. NULLs sort last either way.
        `hits_only` — bool
            Couplings only: rows with `high_precision_hit` set
        `min_pcontact` — float (optional)
            Couplings only: rows with `pcontact` at least this
        `min_neffoverL` — float (optional)
            Couplings only: rows with `neffoverL` (Beff/L) at least this
        `confident_only` — bool
            Couplings only: rows with `confidence_flag` set

        A filter on a column the database does not have (an older schema) is
        ignored.

        Returns
        -------
        `tuple`
            `(rows, total, page)`: the rows as dicts, the number of matching
            rows, and the page actually returned (clamped to the last page)
        """
        table, _ = self._kind(kind)
        shown = [c for c, _, _ in self.ShownColumns(kind)]
        if sort_col not in shown:
            sort_col, sort_dir = self.DefaultSort(kind)
        listing = self.Listing(kind)
        if listing is None or 'status' not in listing.columns:
            return [], 0, 0
        cols = listing.columns
        mask = cols['status'] == STATUS[status]
        if kind == 'couplings':
            if hits_only and 'high_precision_hit' in cols:
                mask &= cols['high_precision_hit'] == 1
            if confident_only and 'confidence_flag' in cols:
                mask &= cols['confidence_flag'] == 1
            for col, minimum in (('pcontact', min_pcontact), ('neffoverL', min_neffoverL)):
                if minimum is not None and col in cols:
                    mask &= cols[col] >= float(minimum)       # NaN (NULL) never passes
        at = listing.Select(mask, sort_col, str(sort_dir).lower() != 'asc')
        total = int(at.size)
        page_size = max(1, int(page_size))
        last = max(0, math.ceil(total / page_size) - 1)
        page = min(max(0, int(page)), last)
        ids = listing.ids[at[page * page_size:(page + 1) * page_size]]
        return self._rows(table, ['id', 'status'] + shown, ids), total, page

    # -- search ---------------------------------------------------------------
    @staticmethod
    def Tokens(text):
        """Split a search text on whitespace, commas and semicolons."""
        return [t for t in re.split(r'[\s,;]+', str(text or '').strip()) if t][:SEARCH_MAX_TOKENS]

    def Proteins(self):
        """`ProteinIndex` of the protein IDs in both job tables."""
        listings = tuple(self.Listing(k) for k in ('alignments', 'couplings'))
        with self._lock:
            if self._proteins is not None and all(a is b for a, b in zip(self._proteins[0], listings)):
                return self._proteins[1]
        index = ProteinIndex(p for listing in listings if listing is not None for p in listing.vocabulary)
        with self._lock:
            self._proteins = (listings, index)
        return index

    def _resolve(self, tokens, proteins, named):
        """
        What each search word stands for: `(asked, pairs, loose)`, the protein
        lists of the words that name proteins, the (A list, B list) of the
        words that name a pair ("A-B"), and the `Match` of every word matched
        loosely. Words that are job names (`named`) stand for themselves.
        """
        asked, pairs, loose = [], [], []
        for t in tokens:
            if t in named:
                continue
            if t in proteins:
                asked.append([t])
                continue
            # "A-B" for the pair of A and B, whichever way round the job is named;
            # an ID may hold a hyphen itself (isoforms: Q9-2), so try every one
            halves = [(t[:k], t[k + 1:]) for k, ch in enumerate(t) if ch == '-' and 0 < k < len(t) - 1]
            exact = [([a], [b]) for a, b in halves if a in proteins and b in proteins]
            if exact:
                pairs += exact
                continue
            match = proteins.Resolve(t, similar=not halves)
            if not match.pids:
                for a, b in halves:
                    ma, mb = proteins.Resolve(a), proteins.Resolve(b)
                    if ma.pids and mb.pids:
                        pairs.append((ma.pids, mb.pids))
                        loose += [m for m in (ma, mb) if m.how != 'exact']
                        break
                else:
                    if halves:
                        match = proteins.Resolve(t)
                    asked.append(match.pids)
                    loose.append(match)
                continue
            asked.append(match.pids)
            loose.append(match)
        return asked, pairs, loose

    def _search(self, tokens, limit):
        proteins = self.Proteins()
        couple, align = self.Listing('couplings'), self.Listing('alignments')
        named = {}
        if couple is not None:
            # job names are unique and indexed: ask the database
            with closing(self.connect()) as conn:
                named = {r['name']: r['id'] for r in conn.execute(
                    f"SELECT id, name FROM {quote_identifier(self.couple_table)} "
                    f"WHERE name IN ({', '.join('?' * len(tokens))})", tokens)}
        asked, pairs, loose = self._resolve(tokens, proteins, named)

        # the proteins asked for, then those of the pairs asked for
        pids = [p for found in asked for p in found]
        couplings, couple_total = [], 0
        if couple is not None and {'pid1', 'pid2'} <= set(couple.columns):
            p1, p2 = couple.columns['pid1'], couple.columns['pid2']
            mask = np.zeros(len(couple), dtype=bool)
            if pids and len(tokens) == 1:
                # one word: every pair its protein (or proteins) is part of
                codes = couple.Codes(pids)
                mask |= np.isin(p1, codes) | np.isin(p2, codes)
            elif pids:
                # several: the pairs that join the proteins of two different words.
                # A pair qualifies unless one of its proteins belongs to no word, or
                # both belong to the same single word (a loose word's own proteins).
                count = np.zeros(len(couple.vocabulary) + 1, dtype=np.int32)    # the last: NULL
                only = np.full(len(couple.vocabulary) + 1, -1, dtype=np.int32)
                for word, found in enumerate(asked):
                    codes = np.unique(couple.Codes(found))
                    count[codes] += 1
                    only[codes] = np.where(count[codes] == 1, word, -1)
                c1, c2, o1, o2 = count[p1], count[p2], only[p1], only[p2]
                mask |= (c1 > 0) & (c2 > 0) & ~((c1 == 1) & (c2 == 1) & (o1 == o2))
            paired = np.zeros(len(couple), dtype=bool)
            paired[couple.Positions(list(named.values()))] = True
            if pairs:
                n = len(couple.vocabulary) + 1
                wanted = [x * n + y for a, b in pairs for ca in couple.Codes(a) for cb in couple.Codes(b)
                          for x, y in ((ca, cb), (cb, ca))]
                paired |= np.isin(p1.astype(np.int64) * n + p2, np.array(wanted, dtype=np.int64))
            mask |= paired
            # both proteins of a pair found by its name, either way round
            for codes in (p1[paired], p2[paired]):
                pids += [couple.vocabulary[c] for c in np.unique(codes[codes >= 0])]
            sort_col, sort_dir = self.DefaultSort('couplings')
            at = couple.Select(mask, sort_col, sort_dir == 'desc')
            couple_total = int(at.size)
            shown = [c for c, _, _ in self.ShownColumns('couplings')]
            couplings = self._rows(self.couple_table, ['id', 'status'] + shown, couple.ids[at[:limit]])

        alignments, align_total = [], 0
        if align is not None and 'pid' in align.columns:
            mask = np.isin(align.columns['pid'], align.Codes(dict.fromkeys(pids)))
            at = align.Select(mask, 'pid')
            align_total = int(at.size)
            shown = [c for c, _, _ in self.ShownColumns('alignments')]
            alignments = self._rows(self.align_table, ['id', 'status'] + shown, align.ids[at[:limit]])
        return {'alignments': alignments, 'alignments_total': align_total,
                'couplings': couplings, 'couplings_total': couple_total, 'loose': loose}

    def Search(self, text, limit=SEARCH_LIMIT):
        """
        Find alignment and coupling jobs by job name or protein ID.

        - One word: the alignment of that protein, and the coupling job of
          that name or every pair the protein is part of.
        - Two or more words: those proteins' alignments, and the coupling
          jobs among them whatever the order of the IDs (two IDs find their
          pair), as well as jobs named by any word. A pair has to join the
          proteins of two different words.
        - A pair name written the other way round ("B-A") finds the job "A-B".

        A word that is no job name or protein ID is matched loosely
        (`ProteinIndex.Resolve`): in any case, as a UniProt entry name without
        the species (`ScoA` for `SCOA_HELPY`), as the start or part of IDs, or
        as an ID spelled alike. Such a word may stand for several proteins;
        with one word, every pair of any of them is listed, with several, only
        pairs between two words. A pair name is matched loosely half by half
        ("scoa-scob").

        Returns
        -------
        `dict`
            `tokens`, `alignments` / `couplings` (row dicts, at most `limit`
            each, couplings highest log LR first), `alignments_total` /
            `couplings_total`, and `loose`: the `Match` of each word matched
            loosely, `how` None for a word that matched nothing
        """
        tokens = self.Tokens(text)
        if not tokens:
            return {'tokens': [], 'alignments': [], 'alignments_total': 0,
                    'couplings': [], 'couplings_total': 0, 'loose': []}
        result = self._search(tokens, limit)
        result['tokens'] = tokens
        return result

    def ResolvePair(self, text):
        """
        The one coupling job a text names: an exact job name, a reversed name,
        or two protein IDs. Returns `(name, message)`; `name` is None unless
        exactly one job matches.
        """
        tokens = self.Tokens(text)
        if not tokens:
            return None, "Type a pair name, or two protein IDs."
        row = self.CouplingRow(' '.join(tokens)) if len(tokens) == 1 else None
        if row is not None:
            return row['name'], None
        found = self.Search(text, limit=2)
        n = found['couplings_total']
        if n == 1:
            return found['couplings'][0]['name'], None
        if n == 0:
            return None, f"No coupling job matches {' '.join(tokens)!r}."
        return None, (f"{n:,} coupling jobs match {' '.join(tokens)!r}; give the pair name or "
                      "two protein IDs, or use Search to list them.")

    # -- pairs ----------------------------------------------------------------
    def CouplingRow(self, name):
        """The couplings row named `name` as a dict, or None."""
        with closing(self.connect()) as conn:
            row = conn.execute(f"SELECT * FROM {quote_identifier(self.couple_table)} WHERE name = ?",
                               (name,)).fetchone()
        return None if row is None else dict(row)

    def AlignmentLength(self, pid):
        """`alignments.length` of a protein: the full width of its alignment."""
        with closing(self.connect()) as conn:
            row = conn.execute(f"SELECT length FROM {quote_identifier(self.align_table)} WHERE pid = ?",
                               (pid,)).fetchone()
        return None if row is None or row[0] is None else int(row[0])

    def ScoreSource(self, row):
        """Where a coupling row's score is kept, as text."""
        if row.get('score_file_id') is not None:
            return f"msv shard {int(row['score_file_id']):03d}"
        return "zarr store"

    def JRecord(self, row):
        """
        The pair's J record (`utils.JRecord`), from its row's `J_COLUMNS`.

        Raises
        ------
        `JNotAvailable`
            When the row points at no J record, or at a shard that is not here
        `ValueError` / `OSError`
            When the record cannot be read
        """
        location = [_row_value(row, col) for col in J_COLUMNS]
        if any(v is None for v in location):
            raise JNotAvailable("No J matrix is stored for this pair.")
        file_id, offset, length = (int(v) for v in location)
        path = shard_path(self.couplings_dir, self.j_prefix, file_id)
        if not os.path.isfile(path):
            raise JNotAvailable(f"This pair's J matrices are in {os.path.basename(path)}, "
                                f"which is not in {self.couplings_dir}.")
        key = (row.get('name'), path, offset, length)
        with self._j_lock:
            if key in self._j_records:
                self._j_records.move_to_end(key)
                return self._j_records[key]
        record = JRecord(self.couplings_dir, self.j_prefix, file_id, offset, length)
        if record.name != row.get('name'):
            raise ValueError(f"the J record at {os.path.basename(path)}:{offset} belongs to "
                             f"{record.name!r}, not {row.get('name')!r}")
        with self._j_lock:
            self._j_records[key] = record
            while len(self._j_records) > J_RECORD_CACHE_SIZE:
                self._j_records.popitem(last=False)
        return record

    def _load_pair(self, name):
        """The pair's `WebviewAnalyzer`; cached by `LoadPair` (failures are not)."""
        row = self.CouplingRow(name)
        if row is None:
            raise KeyError(f"No coupling job named {name!r}")
        n_eff = row.get('effnumber')
        n_eff = float(n_eff) if n_eff is not None else None
        if row.get('score_file_id') is not None:
            record = read_score_record(self.couplings_dir, self.couple_table, row['score_file_id'],
                                       row['score_offset'], row['score_len'])
            chain_a = None if record.get('lengthes') else self.AlignmentLength(row['pid1'])
            return WebviewAnalyzer.FromScoreRecord(record, chainA_length=chain_a, N_eff=n_eff,
                                                   pair_name=name)
        path, _ = get_hashed_file_path(name, row.get('file_hash'), self.couplings_dir)
        if os.path.isdir(path):
            keys = set(zarr.open_group(path, mode='r').array_keys())
            for group in ('couplings', self.method):
                if group in keys:
                    try:
                        return WebviewAnalyzer.FromZarr(path, group, N_eff=n_eff, pair_name=name)
                    except ValueError:
                        return WebviewAnalyzer.FromZarr(path, group, N_eff=n_eff, pair_name=name,
                                                        chainA_length=self.AlignmentLength(row['pid1']))
        status = STATUS_NAMES.get(row.get('status'), row.get('status'))
        raise PairNotAvailable(f"{name} has no stored coupling score (status: {status})")

    def _query_sequence(self, pid):
        """The query sequence of a protein's alignment, or None if it is not here."""
        try:
            store = os.path.join(self.monomers_dir, pid)
            return decode_alignment_row(zarr.open_group(store, mode='r')['align'][0])
        except Exception:
            return None


# -- presentation helpers --------------------------------------------------------

#: Plot tokens, in step with Bootstrap's body text and borders
INK = '#212529'
INK_2 = '#6c757d'
SURFACE = '#ffffff'
AXIS = '#ced4da'
#: sequential blue, surface -> 700: magnitude of a coupling score
SEQUENTIAL = ['#ffffff', '#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e']
#: diverging blue <-> red around a gray zero: sign of a J entry
DIVERGING = [[0.0, '#338ced'], [0.5, '#efefef'], [1.0, '#ec4647']]
FONT = ('system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", "Noto Sans", '
        '"Liberation Sans", Arial, sans-serif')

#: The couplings columns that locate a pair's J record (`ProjectStore.JRecord`)
J_COLUMNS = ('J_file_id', 'J_offset', 'J_len')
#: J records kept open, with their pair lists (and whole blocks, up to 16 MB a record)
J_RECORD_CACHE_SIZE = 8

#: Rows per page offered for finished jobs
PAGE_SIZES = (25, 50, 100, 200)
#: Query parameters at their default value are left out of a page's URL
JOBS_DEFAULTS = {'status': 'DONE', 'size': '50', 'page': '1'}
PAIR_DEFAULTS = {'view': 'inter', 'scale': 'raw'}
#: Columns sorted A to Z on their first click; the others start highest first
TEXT_COLUMNS = ('name', 'pid', 'pid1', 'pid2')

#: Narrowest window (CSS px) that shows the sidebar from the start: a desktop
#: monitor. Laptops, the smallest screens supported, open with it collapsed.
SIDEBAR_SHOWN_FROM = 1600

# The toggle button flips `mv-toggled` on the wrapper: on a big screen that
# hides the sidebar, on a laptop it shows it. Shown, the sidebar always takes
# its own column and the page moves over; it never covers the page.
PAGE_CSS = """
:root { --mv-sidebar-width: 15rem; --mv-topbar-height: 3.5rem; }
body { background-color: var(--bs-tertiary-bg); }
.mv-topbar { height: var(--mv-topbar-height); }
.mv-sidebar {
  position: fixed; top: var(--mv-topbar-height); bottom: 0; left: 0; z-index: 1035;
  width: var(--mv-sidebar-width); overflow-y: auto; padding: 1rem .75rem;
  background-color: var(--bs-body-bg); border-right: var(--bs-border-width) solid var(--bs-border-color);
  transform: translateX(-100%); transition: transform .2s ease-in-out;
}
.mv-main { padding: 1.5rem; min-width: 0; transition: margin-left .2s ease-in-out; }
.mv-toggled .mv-sidebar { transform: none; }
.mv-toggled .mv-main { margin-left: var(--mv-sidebar-width); }
@media (min-width: @SHOWN_FROM@px) {
  .mv-sidebar { transform: none; }
  .mv-main { margin-left: var(--mv-sidebar-width); }
  .mv-toggled .mv-sidebar { transform: translateX(-100%); }
  .mv-toggled .mv-main { margin-left: 0; }
}
@media (prefers-reduced-motion: reduce) { .mv-sidebar, .mv-main { transition: none; } }
.mv-sidebar .nav-link { display: flex; align-items: center; gap: .6rem; color: var(--bs-body-color); }
.mv-sidebar .nav-link:hover { background-color: var(--bs-secondary-bg); }
.mv-sidebar .nav-link.active, .mv-sidebar .nav-link.active:hover {
  color: #fff; background-color: var(--bs-primary);
}
.mv-nav-heading {
  margin: 1.25rem 1rem .25rem; font-size: .75rem; font-weight: 600; letter-spacing: .05em;
  text-transform: uppercase; color: var(--bs-secondary-color);
}
.mv-nav-pair {
  margin: 0 1rem .5rem; font-size: .875rem; color: var(--bs-secondary-color);
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}
.mv-stat { font-size: 2rem; font-weight: 600; line-height: 1.2; font-variant-numeric: tabular-nums; }
.mv-progress { height: .5rem; }
.mv-table { font-variant-numeric: tabular-nums; }
.mv-table th, .mv-table td { white-space: nowrap; }
.mv-table thead th { font-weight: 600; }
.mv-table thead th a { color: inherit; text-decoration: none; }
.mv-table thead th a:hover { text-decoration: underline; }
.mv-scroll { max-height: 640px; overflow-y: auto; }
.mv-radio-group .form-check { padding-left: 0; margin: 0; }
.mv-radio-group .btn-group > .form-check:not(:last-child) > .btn {
  border-top-right-radius: 0; border-bottom-right-radius: 0;
}
.mv-radio-group .btn-group > .form-check:not(:first-child) > .btn {
  border-top-left-radius: 0; border-bottom-left-radius: 0; margin-left: -1px;
}
""".replace('@SHOWN_FROM@', str(SIDEBAR_SHOWN_FROM))

INDEX_STRING = """<!DOCTYPE html>
<html lang="en">
<head>
{%metas%}
<title>{%title%}</title>
{%favicon%}
{%css%}
<style>""" + PAGE_CSS + """</style>
</head>
<body>
{%app_entry%}
<footer>{%config%}{%scripts%}{%renderer%}</footer>
<script>
// The app puts pages back where they were scrolled itself (see create_app).
history.scrollRestoration = 'manual';
// A click that leaves a finished-jobs view (a link, a header, a pager button) first
// records how far it is scrolled. It runs in the capture phase, before the URL changes.
document.addEventListener('click', function () {
  if (/\\/jobs(\\/|$)/.test(location.pathname) && document.getElementById('jobs-pagination')) {
    sessionStorage.setItem('mv-scroll:' + location.pathname + location.search, String(window.scrollY));
  }
}, true);
</script>
</body>
</html>"""


def _row_value(row, column):
    """A row's value of `column`, matched without case as SQLite matches column names."""
    if column in row:
        return row[column]
    column = column.lower()
    return next((v for k, v in row.items() if k.lower() == column), None)


def _fmt(value, fmt):
    """Text of one table cell."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return '—'
    if fmt == 'int':
        return f"{int(round(float(value))):,}"
    if fmt in ('f2', 'f3', 'f4'):
        return f"{float(value):.{fmt[1]}f}"
    if fmt == 'bool':
        return 'Yes' if bool(value) else 'No'
    return str(value)


def _age(seconds):
    if seconds is None:
        return '—'
    seconds = max(0, time.time() - float(seconds))
    if seconds < 90:
        return f"{seconds:.0f} s ago"
    if seconds < 5400:
        return f"{seconds / 60:.0f} min ago"
    if seconds < 172800:
        return f"{seconds / 3600:.1f} h ago"
    return f"{seconds / 86400:.1f} d ago"


def _percent(part, whole):
    return 0.0 if not whole else 100.0 * part / whole


def _figure_layout(**extra):
    layout = dict(
        font=dict(family=FONT, color=INK, size=12),
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        margin=dict(l=60, r=20, t=40, b=50),
        hoverlabel=dict(bgcolor=SURFACE, bordercolor=AXIS, font=dict(family=FONT, color=INK)),
    )
    layout.update(extra)
    return layout


def _axis(title, **extra):
    axis = dict(title=dict(text=title, font=dict(color=INK_2)), showgrid=False, zeroline=False,
                linecolor=AXIS, tickcolor=AXIS, tickfont=dict(color=INK_2), ticks='outside')
    axis.update(extra)
    return axis


def _ramp_color(ramp, position):
    """The colour at `position` (0-1) of evenly spaced hex colours, blended in RGB as plotly does."""
    x = min(max(float(position), 0.0), 1.0) * (len(ramp) - 1)
    i = min(int(x), len(ramp) - 2)
    a, b = (tuple(int(c.lstrip('#')[k:k + 2], 16) for k in (0, 2, 4)) for c in ramp[i:i + 2])
    return '#' + ''.join(f"{round(u + (v - u) * (x - i)):02x}" for u, v in zip(a, b))


def _nice_step(span, ticks):
    """A round tick step (1, 2, 2.5 or 5 times a power of ten) for about `ticks` ticks over `span`,
    and the decimals its labels need."""
    raw = span / ticks
    power = math.floor(math.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if m * 10 ** power >= raw * (1 - 1e-9):
            break
    power += m == 10
    m = 1 if m == 10 else m
    return m * 10 ** power, max(0, -power) + (m == 2.5)


def _tick_label(value, decimals):
    return '0' if value == 0 else f"{value:.{decimals}f}"


class ScoreScale:
    """
    How a coupling heatmap colours its scores: 0 to `top` onto the sequential
    ramp, scores below 0 as 0.

    With a `cut` (the score of the HEATMAP_TOP_PAIRS-th strongest residue pair)
    the mapping bends there: scores from `cut` to `top` take the darker `share`
    of the ramp and lower scores the lighter rest, each part linear. Without a
    cut, or one outside (0, `top`), it is linear.
    """

    def __init__(self, top, cut=None, share=HEATMAP_TOP_SHARE, ramp=SEQUENTIAL):
        self.top = float(top)
        self.cut = float(cut) if cut is not None and 0 < cut < top else None
        self.share = float(share)
        self.ramp = list(ramp)

    def Position(self, scores):
        """Where on the ramp (0-1) each score falls."""
        v = np.clip(np.asarray(scores, dtype=float), 0, self.top)
        if self.cut is None:
            return v / self.top
        low = 1 - self.share
        return np.where(v <= self.cut, low * v / self.cut,
                        low + self.share * (v - self.cut) / (self.top - self.cut))

    def Score(self, position):
        """The score at a ramp position (0-1); the inverse of `Position`."""
        if self.cut is None:
            return position * self.top
        low = 1 - self.share
        if position <= low:
            return position / low * self.cut
        return self.cut + (position - low) / self.share * (self.top - self.cut)

    def Colorscale(self):
        """The plotly colorscale for zmin=0, zmax=`top` that gives each score its ramp colour."""
        n = len(self.ramp) - 1
        stops = {round(self.Score(i / n) / self.top, 9): color for i, color in enumerate(self.ramp)}
        if self.cut is not None:      # the bend: plotly blends linearly between stops
            stops.setdefault(round(self.cut / self.top, 9), _ramp_color(self.ramp, 1 - self.share))
        return [[p, stops[p]] for p in sorted(stops)]

    def Ticks(self, ticks=4):
        """Colour bar ticks as (ramp positions, labels)."""
        if self.cut is None:
            step, decimals = _nice_step(self.top, ticks)
            values = [k * step for k in range(int(self.top / step + 1e-9) + 1)]
            return [float(p) for p in self.Position(values)], [_tick_label(v, decimals) for v in values]
        step, decimals = _nice_step(self.top - self.cut, ticks)
        low = 1 - self.share
        upper = [k * step for k in range(math.ceil(self.cut / step - 1e-9), int(self.top / step + 1e-9) + 1)]
        # keep clear of the cut's own label
        upper = [v for v in upper if self.Position(v) - low >= 0.06]
        labels = ['0', self.Label(self.cut)] + [_tick_label(v, decimals) for v in upper]
        if not upper:
            upper, labels = [self.top], labels + [self.Label(self.top)]
        return [float(p) for p in self.Position([0, self.cut] + upper)], labels

    def Label(self, score, ticks=4):
        """A score between the cut and the top, with the digits that tell it from the ticks there."""
        if self.cut is None or not score > 0:
            return f"{score:.3g}"
        _, decimals = _nice_step(self.top - self.cut, ticks)
        return f"{score:.{max(3, decimals + math.floor(math.log10(score)) + 1)}g}"


def _query_residue(sequence, residue):
    """The query sequence's letter at 1-based `residue`, or None if unknown."""
    if sequence and 1 <= int(residue) <= len(sequence):
        return sequence[int(residue) - 1]
    return None


def _residue_text(chain, residue, sequence):
    """'A:K45' with the query residue when the sequence is known, else 'A:45'."""
    return f"{chain}:{_query_residue(sequence, residue) or ''}{int(residue)}"


def _query(search):
    """The parameters of a URL query string ('?a=1&b=2'), one value per name."""
    return dict(urllib.parse.parse_qsl((search or '').lstrip('?')))


def _url(path, params=None):
    """`path` with `params` as its query string; empty values are left out."""
    params = {k: str(v) for k, v in (params or {}).items() if v is not None and v != ''}
    return path + ('?' + urllib.parse.urlencode(params) if params else '')


def _clean(params, defaults):
    """`params` as text, without empty values and values at their default."""
    return {k: str(v) for k, v in params.items()
            if v is not None and v != '' and defaults.get(k) != str(v)}


def _int(text, default=None):
    try:
        return int(text)
    except (TypeError, ValueError):
        return default


def _float(text):
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


_RESIDUE = re.compile(r'^\s*([AB])\s*:?\s*(\d+)\s*$', re.IGNORECASE)


def _parse_residue(text):
    """'A12' or 'b:7' -> ('A', 12) / ('B', 7); None if `text` names no residue."""
    match = _RESIDUE.match(str(text or ''))
    return (match.group(1).upper(), int(match.group(2))) if match else None


# -- the app ---------------------------------------------------------------------

def create_app(store):
    """
    Build the Dash app for one project.

    The URL is the state of every page (see the module docstring): the
    controls of a page write the URL, and one router callback renders the page
    from it. Pair pages take the coupling job's name as their parameter.

    Parameters
    ----------
    `store` — ProjectStore

    Returns
    -------
    `dash.Dash`
    """
    import dash_bootstrap_components as dbc
    import pandas as pd
    import plotly.graph_objects as go
    from dash import Dash, Input, Output, State, dcc, html, no_update
    from dash.exceptions import PreventUpdate
    from flask_caching import Cache

    app = Dash(__name__, title=f"massivora · {store.name}", update_title=None,
               suppress_callback_exceptions=True,
               external_stylesheets=[dbc.themes.BOOTSTRAP, dbc.icons.FONT_AWESOME],
               meta_tags=[{'name': 'viewport', 'content': 'width=device-width, initial-scale=1'}])
    app.index_string = INDEX_STRING
    # Rendered pair pages and search results, in this server's memory (see
    # `pair_page` and `search_results`). When it holds more than PAGE_CACHE_SIZE
    # pages, a third of them are dropped.
    page_cache = Cache(app.server, config={'CACHE_TYPE': 'SimpleCache', 'CACHE_DEFAULT_TIMEOUT': 0,
                                           'CACHE_THRESHOLD': PAGE_CACHE_SIZE})

    # -- URLs -----------------------------------------------------------------
    def href(path, params=None):
        """A link to `path` of this app (under its URL prefix), with a query."""
        return _url(app.get_relative_path(path), params)

    def pair_href(name, j=False, params=None):
        """The coupling matrix of a job, or with `j` its J matrix page."""
        return href(f"/pair/{urllib.parse.quote(name, safe='')}" + ('/j' if j else ''), params)

    def jobs_href(kind, params=None):
        return href(f"/jobs/{kind}", params)

    def search_href(text):
        return href('/search', {'q': text})

    def path_parts(pathname):
        """The decoded segments of a path of this app: '/pair/A-B/j' -> ['pair', 'A-B', 'j']."""
        try:
            stripped = app.strip_relative_path(pathname or '/') or ''
        except Exception:           # outside the app's prefix
            return None
        return [urllib.parse.unquote(p) for p in stripped.split('/') if p]

    def jobs_kind(parts):
        """The kind of a finished-jobs page's path segments ('/jobs' is couplings), else None."""
        if not parts or parts[0] != 'jobs' or len(parts) > 2:
            return None
        kind = parts[1] if len(parts) == 2 else 'couplings'
        return kind if kind in ('couplings', 'alignments') else None

    def remembered_jobs_href(memory, kind=None):
        """
        Finished jobs of `kind` (default: the kind last viewed) as last viewed
        in this tab, or None for a kind not viewed yet. `memory` maps a kind to
        its query string, as `remember_jobs` stores it.
        """
        memory = memory or {}
        kind = kind or memory.get('last') or 'couplings'
        query = memory.get(kind)
        if query is None:
            return None
        return href(f"/jobs/{kind}") + (f"?{query}" if query else '')

    # -- small builders -------------------------------------------------------
    def icon(name, extra=''):
        return html.I(className=f"{name} {extra}".strip(), **{'aria-hidden': 'true'})

    def alert(children, color, icon_name=None):
        if not children:
            return None
        children = list(children) if isinstance(children, list) else [children]
        if icon_name:
            children.insert(0, icon(icon_name, 'me-2'))
        return dbc.Alert(children, color=color, class_name='py-2')

    def error(text):
        return alert(text, 'danger', 'fa-solid fa-triangle-exclamation')

    def info(text):
        return alert(text, 'info', 'fa-solid fa-circle-info')

    def muted(text):
        return html.P(text, className='text-body-secondary mb-0')

    def status_cell(value):
        for v, label, name, tone in STATUS_ROWS:
            if v == value:
                return html.Span([icon(f"{name} fa-fw text-{tone}", 'me-1'), label],
                                 className='text-nowrap')
        return str(value)

    def page_header(title, icon_name, subtitle=None, actions=None):
        return html.Div([
            html.Div([
                html.H1([icon(icon_name, 'me-2 text-body-secondary'), title], className='h4 mb-1 text-break'),
                html.Div(subtitle, className='text-body-secondary small') if subtitle else None,
            ], className='me-auto'),
            html.Div(actions, className='d-flex flex-wrap align-items-center gap-2') if actions else None,
        ], className='d-flex flex-wrap align-items-start gap-2 mb-3')

    def card(header, body, footer=None, body_class=None, class_name='mb-3'):
        parts = [dbc.CardHeader(header)] if header is not None else []
        parts.append(dbc.CardBody(body, class_name=body_class))
        if footer is not None:
            parts.append(dbc.CardFooter(footer))
        return dbc.Card(parts, class_name=f"shadow-sm {class_name}")

    def frame_table(df, numeric=(), headers=None, highlight=None):
        """
        `df` as a Bootstrap table. Cells may hold components (links, icons).
        `numeric` columns align right, `headers` maps a column to the content
        of its header cell, and the row at position `highlight` is marked.
        """
        table = dbc.Table.from_dataframe(df, striped=True, bordered=False, hover=True,
                                         responsive=True, class_name='mv-table align-middle mb-0')
        thead, tbody = table.children
        right = [col in numeric for col in df.columns]
        for th, col, r in zip(thead.children[0].children, df.columns, right):
            if headers and col in headers:
                th.children = headers[col]
            if r:
                th.className = 'text-end'
        for tr in tbody.children:
            for td, r in zip(tr.children, right):
                if r:
                    td.className = 'text-end'
        if highlight is not None:
            tbody.children[highlight].className = 'table-active'
        return table

    def job_table(kind, rows, with_status=False, sort=None, pair_link=None):
        """
        Jobs as a table: pair names open the pair (`pair_link` gives the URL),
        protein IDs search for the protein's jobs. With `sort`, a
        `(column, direction, url_of_column)` triple, the headers sort.
        """
        pair_link = pair_link or pair_href
        spec = store.ShownColumns(kind)
        columns = (['Status'] if with_status else []) + [title for _, title, _ in spec]
        records = []
        for row in rows:
            rec = {'Status': status_cell(row.get('status'))} if with_status else {}
            for col, title, fmt in spec:
                value = row.get(col)
                if value is not None and col == 'name' and kind == 'couplings':
                    rec[title] = dcc.Link(value, href=pair_link(value), title='Open the coupling matrix')
                elif value is not None and col in ('pid', 'pid1', 'pid2'):
                    rec[title] = dcc.Link(value, href=search_href(value),
                                          title='Search the jobs of this protein')
                else:
                    rec[title] = _fmt(value, fmt)
            records.append(rec)
        headers = None
        if sort is not None:
            sort_col, sort_dir, sort_url = sort
            headers = {}
            for col, title, _ in spec:
                if col == sort_col:
                    arrow = icon('fa-solid fa-sort-up' if sort_dir == 'asc' else 'fa-solid fa-sort-down', 'ms-1')
                else:
                    arrow = icon('fa-solid fa-sort', 'ms-1 text-body-tertiary')
                headers[title] = dcc.Link([title, arrow], href=sort_url(col), title=f"Sort by {title}")
        numeric = {title for _, title, fmt in spec if fmt not in ('text', 'bool')}
        return frame_table(pd.DataFrame(records, columns=columns), numeric, headers)

    def load(name):
        try:
            return store.LoadPair(name), None
        except (KeyError, PairNotAvailable) as e:
            return None, str(e.args[0] if e.args else e)
        except Exception as e:      # unreadable shard, missing store, ...
            logger.exception(f"Cannot load the coupling matrix of {name}")
            return None, f"Cannot load the coupling matrix of {name}: {e}"

    # -- the shell: top bar, sidebar, page ------------------------------------
    nav_main = (('status', 'Status', 'fa-solid fa-gauge-high', href('/status')),
                ('jobs', 'Finished jobs', 'fa-solid fa-list-check', jobs_href('couplings')),
                ('search', 'Search', 'fa-solid fa-magnifying-glass', href('/search')))
    nav_pair = (('matrix', 'Coupling matrix', 'fa-solid fa-table-cells', href('/pair')),
                ('j', 'J matrix', 'fa-solid fa-border-all', href('/pair', {'show': 'j'})))
    nav_keys = [key for key, _, _, _ in nav_main + nav_pair]

    def nav(items):
        return dbc.Nav([dbc.NavItem(dbc.NavLink([icon(name, 'fa-fw'), html.Span(label)], href=url,
                                                id=f"nav-{key}"))
                        for key, label, name, url in items], vertical=True, pills=True)

    sidebar = html.Nav([
        nav(nav_main),
        html.Div('Pair', className='mv-nav-heading'),
        html.Div(id='nav-pair-name', className='mv-nav-pair'),
        nav(nav_pair),
        html.Hr(),
        html.Div([
            html.Div([icon('fa-solid fa-database', 'me-1'), 'Job database'], className='fw-semibold'),
            html.Div(store.db_path, className='text-break mb-2'),
            html.Div([icon('fa-solid fa-folder-open', 'me-1'), 'Working directory'], className='fw-semibold'),
            html.Div(store.project_path, className='text-break'),
        ], className='small text-body-secondary px-2'),
    ], id='sidebar', className='mv-sidebar', **{'aria-label': 'Main navigation'})

    topbar = dbc.Navbar(dbc.Container([
        html.Button(icon('fa-solid fa-bars fa-lg'), id='sidebar-toggle', type='button', n_clicks=0,
                    className='btn btn-link text-white px-2 me-2', title='Show or hide the navigation',
                    **{'aria-label': 'Show or hide the navigation', 'aria-controls': 'sidebar'}),
        dbc.NavbarBrand([icon('fa-solid fa-dna', 'me-2'), 'massivora'], href=href('/status'),
                        class_name='me-2'),
        html.Span(store.name, className='navbar-text text-truncate me-auto'),
        dbc.Badge([icon('fa-solid fa-lock', 'me-1'), 'read-only'], color='light', text_color='dark',
                  class_name='ms-2', title='The server never writes to the project'),
    ], fluid=True, class_name='flex-nowrap'), color='dark', dark=True, sticky='top',
        class_name='mv-topbar py-0')

    app.layout = html.Div([
        dcc.Location(id='url', refresh='callback-nav'),
        dcc.Store(id='last-pair', storage_type='session'),
        dcc.Store(id='jobs-memory', storage_type='session'),
        dcc.Store(id='page-title'),
        html.Div(id='title-sink', hidden=True),
        html.Div(id='scroll-sink', hidden=True),
        topbar,
        sidebar,
        html.Main(dcc.Loading(html.Div(id='page'), type='circle', delay_show=300,
                              target_components={'page': 'children'},
                              overlay_style={'visibility': 'visible', 'opacity': 0.5}),
                  id='main', className='mv-main'),
    ], id='app-wrapper', className='mv-wrapper')

    # Showing and hiding the sidebar happens in the browser; the CSS decides
    # what the toggled state means at the window's width.
    app.clientside_callback(
        """
        function(toggles, className) {
            const toggled = (className || '').split(' ').includes('mv-toggled');
            return toggled ? 'mv-wrapper' : 'mv-wrapper mv-toggled';
        }
        """,
        Output('app-wrapper', 'className'),
        Input('sidebar-toggle', 'n_clicks'), State('app-wrapper', 'className'), prevent_initial_call=True)

    app.clientside_callback(
        "function(title) { if (title) { document.title = title; } return window.dash_clientside.no_update; }",
        Output('title-sink', 'children'), Input('page-title', 'data'))

    # A new page starts at its top, except a finished-jobs view, which goes back
    # to where it was scrolled when a click left it (saved by the click
    # listener in INDEX_STRING).
    app.clientside_callback(
        """
        function(children, pathname, search) {
            let y = 0;
            if (/\\/jobs(\\/|$)/.test(pathname || '')) {
                y = Number(sessionStorage.getItem('mv-scroll:' + pathname + (search || ''))) || 0;
            }
            requestAnimationFrame(() => window.scrollTo(0, y));
            return window.dash_clientside.no_update;
        }
        """,
        Output('scroll-sink', 'children'), Input('page', 'children'),
        State('url', 'pathname'), State('url', 'search'), prevent_initial_call=True)

    # -- router ---------------------------------------------------------------
    @app.callback(Output('page', 'children'), Output('last-pair', 'data'), Output('page-title', 'data'),
                  Input('url', 'pathname'), Input('url', 'search'), State('jobs-memory', 'data'))
    def route(pathname, search, memory=None):
        if pathname is None:
            raise PreventUpdate
        parts, params = path_parts(pathname), _query(search)
        last = no_update
        try:
            if parts is None:
                page, title = not_found_page(pathname), 'Not found'
            elif parts in ([], ['status']):
                page, title = status_page(), 'Status'
            elif jobs_kind(parts):
                kind = jobs_kind(parts)
                page, title = jobs_page(kind, params, memory), f"Finished {kind[:-1]} jobs"
            elif parts == ['search']:
                text = params.get('q', '')
                page, title = search_page(text), f"Search {text}".strip()
            elif parts == ['pair']:
                page, title = picker_page(params.get('show') == 'j'), 'Open a pair'
            elif parts[0] == 'pair' and (len(parts) == 2 or (len(parts) == 3 and parts[2] == 'j')):
                name, show_j = parts[1], len(parts) == 3
                row = store.CouplingRow(name)
                if row is None:
                    page = picker_page(show_j, problem=f"No coupling job is named {name!r}.")
                    title = 'Open a pair'
                elif show_j:
                    page, title, last = pair_page(j_page, name, row, params), f"J matrix · {name}", name
                else:
                    page = pair_page(matrix_page, name, row, params)
                    title, last = f"{name} · coupling matrix", name
            else:
                page, title = not_found_page(pathname), 'Not found'
        except sqlite3.Error as e:
            page, title = error(f"Cannot read the job database: {e}"), 'Error'
        return page, last, f"{title} · massivora · {store.name}"

    @app.callback(*[Output(f"nav-{key}", 'active') for key in nav_keys],
                  Output('nav-jobs', 'href'), Output('nav-matrix', 'href'), Output('nav-j', 'href'),
                  Output('nav-pair-name', 'children'),
                  Input('url', 'pathname'), Input('url', 'search'), Input('last-pair', 'data'),
                  Input('jobs-memory', 'data'))
    def nav_state(pathname, search, last, memory=None):
        parts = path_parts(pathname) or []
        section = 'status' if not parts else parts[0]
        if section == 'pair':
            section = 'j' if len(parts) == 3 or _query(search).get('show') == 'j' else 'matrix'
        active = [section == key for key in nav_keys]
        jobs = remembered_jobs_href(memory) or jobs_href('couplings')
        if last:
            return (*active, jobs, pair_href(last), pair_href(last, j=True),
                    html.Span([icon('fa-solid fa-link', 'me-1'), last], title=last))
        return (*active, jobs, href('/pair'), href('/pair', {'show': 'j'}), 'None open yet')

    def not_found_page(pathname):
        return html.Div([
            page_header('Page not found', 'fa-solid fa-circle-question'),
            alert([f"Nothing is served at {pathname}. ",
                   dcc.Link('Go to the project status', href=href('/status')), '.'],
                  'warning', 'fa-solid fa-triangle-exclamation'),
        ])

    # -- status ---------------------------------------------------------------
    def status_page():
        """The progress when the jobs were last counted: reload the page in the
        browser to update it."""
        p = store.Progress()
        counted = p['counted_at']
        when = time.strftime('%H:%M:%S', time.localtime(counted)) if counted else time.strftime('%H:%M:%S')
        return html.Div([
            page_header('Project status', 'fa-solid fa-gauge-high', actions=[
                html.Span(f"Counted at {when} · reload the page to update",
                          className='small text-body-secondary',
                          title="While the job database changes, the jobs are counted again at most "
                                f"every {store.listing_max_age:g} seconds."),
            ]),
            html.Div(status_body(p), id='status-body'),
        ])

    def tile(label, part, whole, note):
        pct = _percent(part, whole)
        return dbc.Col(dbc.Card(dbc.CardBody([
            html.Div(label, className='small text-body-secondary'),
            html.Div(f"{pct:.1f}%", className='mv-stat'),
            dbc.Progress(value=pct, class_name='mv-progress my-2'),
            html.Div(note, className='small text-body-secondary'),
        ]), class_name='h-100 shadow-sm'), md=6, xl=4, class_name='mb-3')

    def status_body(p):
        tiles = []
        align, couple = p['alignments'], p['couplings']
        if align:
            tiles.append(tile('Alignment stage finished', align['finished'], align['total'],
                              f"{align['finished']:,} of {align['total']:,} proteins "
                              f"({align['done']:,} done)"))
        if couple and 'concatenated' in couple:
            tiles.append(tile('Pairs with a concatenated alignment', couple['concatenated'],
                              couple['total'], f"{couple['concatenated']:,} of {couple['total']:,} pairs"))
        if couple:
            tiles.append(tile('Coupling stage finished', couple['finished'], couple['total'],
                              f"{couple['finished']:,} of {couple['total']:,} pairs "
                              f"({couple['done']:,} done)"))
        if not tiles:
            return error("The database holds neither an alignments nor a couplings table.")
        counts = []
        for value, _, _, _ in STATUS_ROWS:
            a = align['counts'].get(value, 0) if align else 0
            c = couple['counts'].get(value, 0) if couple else 0
            if a or c:
                counts.append({'Status': status_cell(value), 'Alignments': f"{a:,}", 'Couplings': f"{c:,}"})
        breakdown = card(
            [icon('fa-solid fa-chart-simple', 'me-2'), 'Jobs by status'],
            frame_table(pd.DataFrame(counts, columns=['Status', 'Alignments', 'Couplings']),
                        numeric={'Alignments', 'Couplings'}),
            footer=html.Small("Finished counts done, failed and skipped jobs: a stage is complete "
                              "when every job is in one of them.", className='text-body-secondary'),
            body_class='p-0')
        if p['running']:
            claims = pd.DataFrame([{'Stage': r['stage'][:-1].capitalize(), 'Job id': str(r['job_id'] or '—'),
                                    'Jobs running': f"{r['running']:,}", 'Oldest claim': _age(r['oldest_claim'])}
                                   for r in p['running']],
                                  columns=['Stage', 'Job id', 'Jobs running', 'Oldest claim'])
            running = card([icon('fa-solid fa-server', 'me-2'), 'Running claims'],
                           frame_table(claims, numeric={'Jobs running'}), body_class='p-0')
        else:
            running = card([icon('fa-solid fa-server', 'me-2'), 'Running claims'],
                           muted('No job is running.'))
        return [dbc.Row(tiles), dbc.Row([dbc.Col(breakdown, lg=6), dbc.Col(running, lg=6)])]

    # -- finished jobs --------------------------------------------------------
    def jobs_page(kind, params, memory=None):
        """
        One page of finished jobs, as the URL's query describes it. `memory`
        holds the query each kind was last viewed with, so its tab returns
        to it.
        """
        status = params.get('status') if params.get('status') in TERMINAL else 'DONE'
        size = _int(params.get('size'), 50)
        size = size if size in PAGE_SIZES else 50
        page = max(1, _int(params.get('page'), 1))
        shown = [col for col, _, _ in store.ShownColumns(kind)]
        sort_col, sort_dir = params.get('sort'), params.get('dir', 'desc')
        if sort_col not in shown:
            sort_col, sort_dir = store.DefaultSort(kind)
        sort_dir = 'asc' if sort_dir == 'asc' else 'desc'
        couplings = kind == 'couplings'
        hits = couplings and params.get('hits') == '1'
        confident = couplings and params.get('confident') == '1'
        min_p = _float(params.get('pcontact')) if couplings else None
        min_beffl = _float(params.get('beffl')) if couplings else None
        rows, total, page0 = store.Jobs(kind, status=status, page=page - 1, page_size=size,
                                        sort_col=sort_col, sort_dir=sort_dir, hits_only=hits,
                                        min_pcontact=min_p, min_neffoverL=min_beffl,
                                        confident_only=confident)
        pages = max(1, math.ceil(total / size))

        def sort_url(col):
            if col == sort_col:
                direction = 'asc' if sort_dir == 'desc' else 'desc'
            else:
                direction = 'asc' if col in TEXT_COLUMNS else 'desc'
            new = dict(params, sort=col, dir=direction)
            new.pop('page', None)
            return jobs_href(kind, _clean(new, JOBS_DEFAULTS))

        def tab_url(k):
            if k == kind:
                return jobs_href(k, _clean(params, JOBS_DEFAULTS))
            return (remembered_jobs_href(memory, k)
                    or jobs_href(k, _clean({'status': status, 'size': size}, JOBS_DEFAULTS)))

        tabs = dbc.Nav([
            dbc.NavItem(dbc.NavLink([icon(name, 'me-2'), label], active=k == kind, href=tab_url(k)))
            for k, label, name in (('couplings', 'Coupling jobs', 'fa-solid fa-link'),
                                   ('alignments', 'Alignment jobs', 'fa-solid fa-align-left'))
        ], class_name='nav-tabs card-header-tabs')

        def minimum(id_, column, value, step, maximum=None):
            return dbc.Col([
                dbc.Label(f"{COUPLE_TITLES[column]} at least", html_for=id_, class_name='small mb-1'),
                dbc.Input(id=id_, type='number', min=0, max=maximum, step=step, value=value,
                          debounce=True, size='sm', placeholder='any'),
            ], xs=6, md=3, xl=2, class_name=None if couplings else 'd-none')

        controls = dbc.Row([
            dbc.Col([dbc.Label('Status', html_for='jobs-status', class_name='small mb-1'),
                     dbc.Select(id='jobs-status', value=status, size='sm',
                                options=[{'label': STATUS_NAMES[STATUS[s]], 'value': s} for s in TERMINAL])],
                    xs=6, md=3, xl=2),
            minimum('jobs-min-pcontact', 'pcontact', min_p, 0.05, maximum=1),
            minimum('jobs-min-beffl', 'neffoverL', min_beffl, 0.1),
            dbc.Col([
                dbc.Switch(id='jobs-confident', value=confident, label='Confident only', class_name='mb-1'),
                dbc.Switch(id='jobs-hits', value=hits, label='High precision hits only', class_name='mb-1'),
            ], xs='auto', class_name='d-flex flex-wrap align-items-end column-gap-4'
                                    + ('' if couplings else ' d-none')),
        ], class_name='g-3 align-items-end')
        if rows:
            body = job_table(kind, rows, sort=(sort_col, sort_dir, sort_url))
            span = f"Rows {page0 * size + 1:,}–{page0 * size + len(rows):,} of {total:,}"
        else:
            body = html.Div(muted('No jobs match.'), className='p-3')
            span = f"No rows of {total:,}" if total else 'No rows'
        listed = store.ListedAt(kind)
        if listed is not None:
            span = html.Span([span, html.Span(
                f" · listed at {time.strftime('%H:%M:%S', time.localtime(listed))}",
                title="The jobs are listed from a copy in memory, read again, at most once a "
                      "minute, while the job database changes.")])
        several = '' if pages > 1 else ' d-none'
        footer = html.Div([
            html.Span(span, className='small text-body-secondary me-auto'),
            dbc.Pagination(id='jobs-pagination', active_page=page0 + 1, max_value=pages, size='sm',
                           fully_expanded=False, first_last=True, previous_next=True,
                           class_name='mb-0' + several),
            dbc.InputGroup([
                html.Label('Page', htmlFor='jobs-goto', className='input-group-text'),
                # no min or max: the browser would send nothing for a number outside
                # them; jobs_navigate takes it to the first or last page instead
                dbc.Input(id='jobs-goto', type='number', placeholder=f"1–{pages:,}",
                          style={'width': '6.5rem'}),
                dbc.Button(icon('fa-solid fa-arrow-right'), id='jobs-goto-go', color='secondary',
                           outline=True, n_clicks=0, title='Go to this page'),
            ], size='sm', class_name='w-auto' + several),
            html.Div([dbc.Label('Rows', html_for='jobs-size', class_name='small mb-0 me-2'),
                      dbc.Select(id='jobs-size', value=str(size), size='sm', style={'width': '5rem'},
                                 options=[{'label': str(n), 'value': str(n)} for n in PAGE_SIZES])],
                     className='d-flex align-items-center'),
        ], className='d-flex flex-wrap align-items-center gap-3')
        return html.Div([
            page_header('Finished jobs', 'fa-solid fa-list-check',
                        subtitle='Done, failed or skipped jobs of either stage. Click a header to sort.'),
            dbc.Card([dbc.CardHeader(tabs), dbc.CardBody(controls, class_name='border-bottom'),
                      body, dbc.CardFooter(footer)], class_name='shadow-sm mb-3'),
        ])

    @app.callback(Output('url', 'href', allow_duplicate=True),
                  Input('jobs-status', 'value'), Input('jobs-min-pcontact', 'value'),
                  Input('jobs-min-beffl', 'value'), Input('jobs-confident', 'value'),
                  Input('jobs-hits', 'value'), Input('jobs-size', 'value'),
                  Input('jobs-pagination', 'active_page'),
                  Input('jobs-goto-go', 'n_clicks'), Input('jobs-goto', 'n_submit'),
                  State('jobs-goto', 'value'), State('jobs-pagination', 'max_value'),
                  State('url', 'pathname'), State('url', 'search'), prevent_initial_call=True)
    def jobs_navigate(status, min_pcontact, min_beffl, confident, hits, size, page,
                      goto_clicks, goto_submit, goto, pages, pathname, search):
        # The URL comes from all the controls together, never from which one
        # fired: Dash also fires this when the router renders the page anew,
        # with every control marked changed, and the controls of a fresh page
        # give back its own URL, so nothing happens then. The page box counts
        # only once its button is clicked or Enter pressed in it, which a fresh
        # page has not had.
        def number(value):
            value = _float(value)
            return None if value is None else f"{value:g}"

        if (goto_clicks or goto_submit) and _int(goto) is not None:
            page = min(max(1, _int(goto)), max(1, _int(pages, 1)))

        old = _clean(_query(search), JOBS_DEFAULTS)
        new = _clean(dict(old, status=status, size=size, pcontact=number(min_pcontact),
                          beffl=number(min_beffl), confident='1' if confident else None,
                          hits='1' if hits else None, page=page), JOBS_DEFAULTS)
        # other filters or page size: start again at the first page
        if {k: v for k, v in new.items() if k != 'page'} != {k: v for k, v in old.items() if k != 'page'}:
            new.pop('page', None)
        if new == old:
            raise PreventUpdate
        return _url(pathname, new)

    # The query each kind of finished jobs was last viewed with, for this
    # browser tab: the sidebar link and the other kind's tab lead back to it.
    @app.callback(Output('jobs-memory', 'data'),
                  Input('url', 'pathname'), Input('url', 'search'), State('jobs-memory', 'data'))
    def remember_jobs(pathname, search, memory):
        kind = jobs_kind(path_parts(pathname))
        if kind is None:
            raise PreventUpdate
        new = dict(memory or {}, last=kind)
        new[kind] = urllib.parse.urlencode(_clean(_query(search), JOBS_DEFAULTS))
        if new == memory:
            raise PreventUpdate
        return new

    # -- search ---------------------------------------------------------------
    def search_page(text):
        form = card(None, [
            dbc.InputGroup([
                dbc.InputGroupText(icon('fa-solid fa-magnifying-glass')),
                dbc.Input(id='search-input', value=text, type='search', autofocus=not text,
                          placeholder='Job name or protein IDs, e.g. P0A7L0 P0A7K2'),
                dbc.Button('Search', id='search-button', color='primary', n_clicks=0),
            ]),
            html.Div("Job name or protein ID. Fuzzy search supported.",
                     className='form-text'),
        ])
        return html.Div([page_header('Search', 'fa-solid fa-magnifying-glass'), form,
                         html.Div(search_results(text), id='search-results')])

    def loose_text(match):
        """How one search word was matched loosely, as text."""
        how = {'case': 'in another case', 'entry': 'entry name without the species',
               'prefix': 'IDs that start with it', 'contains': 'IDs that contain it',
               'similar': 'IDs spelled alike'}
        if match.how is None:
            return [html.Code(match.token), ': nothing']
        shown = ', '.join(match.pids[:8]) + (f" and {len(match.pids) - 8:,} more" if len(match.pids) > 8 else '')
        more = f"; the first {len(match.pids):,} of {match.total:,}" if match.total > len(match.pids) else ''
        return [html.Code(match.token), f" → {shown} ({how[match.how]}{more})"]

    def search_results(text):
        """
        The results of a search: drawn once, then served from `page_cache`
        until the listings they come from are read again.
        """
        tokens = ProjectStore.Tokens(text)
        if not tokens:
            return None
        listed = tuple(store.ListedAt(kind) for kind in ('couplings', 'alignments')
                       if store.Listing(kind) is not None)
        key = 'search:' + hashlib.sha1(repr((tokens, listed)).encode()).hexdigest()
        parts = page_cache.get(key)
        if parts is None:
            parts = draw_search_results(store.Search(text))
            page_cache.set(key, parts)
        return parts

    def draw_search_results(found):
        parts = []
        if found['loose']:
            parts.append(alert([html.Div([icon('fa-solid fa-wand-magic-sparkles', 'me-2'),
                                          'Not an exact ID, matched loosely:'], className='fw-semibold'),
                                html.Ul([html.Li(loose_text(m)) for m in found['loose']],
                                        className='mb-0 mt-1')], 'info'))
        for title, kind, name in (('Alignment jobs', 'alignments', 'fa-solid fa-align-left'),
                                  ('Coupling jobs', 'couplings', 'fa-solid fa-link')):
            rows, total = found[kind], found[f"{kind}_total"]
            header = [icon(name, 'me-2'), title,
                      dbc.Badge(f"{total:,}", color='secondary', pill=True, class_name='ms-2')]
            if total > len(rows):
                header.append(html.Small(f"first {len(rows):,}, highest {COUPLE_TITLES['log_lr_raw']} first",
                                         className='text-body-secondary ms-2'))
            if rows:
                parts.append(card(header, job_table(kind, rows, with_status=True), body_class='p-0'))
            else:
                parts.append(card(header, muted('None found.')))
        return parts

    @app.callback(Output('url', 'href', allow_duplicate=True),
                  Input('search-button', 'n_clicks'), Input('search-input', 'n_submit'),
                  State('search-input', 'value'), State('url', 'search'), prevent_initial_call=True)
    def search_go(clicks, submit, text, search):
        if not (clicks or submit):          # rendered, not clicked
            raise PreventUpdate
        q = ' '.join(ProjectStore.Tokens(text))
        if q == _query(search).get('q', ''):
            raise PreventUpdate
        return href('/search', {'q': q})

    # -- opening a pair ---------------------------------------------------------
    def picker_page(show_j=False, problem=None):
        target = 'J matrix' if show_j else 'coupling matrix'
        form = card(None, [
            dbc.Label('Pair name, or its two protein IDs in either order', html_for='pair-input'),
            dbc.InputGroup([
                dbc.Input(id='pair-input', autofocus=True, placeholder='e.g. P0A7L0-P0A7K2, or P0A7K2 P0A7L0'),
                dbc.Button([icon('fa-solid fa-arrow-right', 'me-1'), 'Open'], id='pair-open',
                           color='primary', n_clicks=0),
            ]),
            dcc.Store(id='pair-target', data='j' if show_j else 'matrix'),
            html.Div(error(problem), id='pair-message', className='mt-3'),
        ])
        rows, total, _ = store.Jobs('couplings', page_size=10)
        if rows:
            sorted_by = store.DefaultSort('couplings')[0]
            title = (f"Highest {COUPLE_TITLES['log_lr_raw']}" if sorted_by == 'log_lr_raw'
                     else 'Finished pairs')
            quick = card([icon('fa-solid fa-ranking-star', 'me-2'), title,
                          html.Small(f"{len(rows)} of {total:,} finished pairs",
                                     className='text-body-secondary ms-2')],
                         job_table('couplings', rows, pair_link=lambda n: pair_href(n, j=show_j)),
                         body_class='p-0')
        else:
            quick = None
        return html.Div([
            page_header('Open a pair', 'fa-solid fa-border-all' if show_j else 'fa-solid fa-table-cells',
                        subtitle=f"Show the {target} of a coupling job"),
            form, quick])

    @app.callback(Output('url', 'href', allow_duplicate=True), Output('pair-message', 'children'),
                  Input('pair-open', 'n_clicks'), Input('pair-input', 'n_submit'),
                  State('pair-input', 'value'), State('pair-target', 'data'), prevent_initial_call=True)
    def pair_open(clicks, submit, text, target):
        if not (clicks or submit):          # rendered, not clicked
            raise PreventUpdate
        name, problem = store.ResolvePair(text)
        if name is None:
            return no_update, error(problem)
        return pair_href(name, j=target == 'j'), None

    # -- a pair -----------------------------------------------------------------
    def pair_page(draw, name, row, params):
        """
        A pair's page from `draw` (`matrix_page` or `j_page`): drawn once,
        then served from `page_cache`.

        The key holds the page, its URL query and the pair's whole database
        row, so a pair that is rescored or recalibrated is drawn again. A page
        that could not load the scores is not kept, since the shard may be
        readable the next time.
        """
        key = 'pair-page:' + hashlib.sha1(repr(
            (draw.__name__, name, sorted(params.items()), sorted(row.items()))).encode()).hexdigest()
        page = page_cache.get(key)
        if page is None:
            page, complete = draw(name, row, params)
            if complete:
                page_cache.set(key, page)
        return page

    def pair_header(name, row, title, icon_name, subtitle, other):
        pid1, pid2 = row.get('pid1'), row.get('pid2')
        return page_header(title, icon_name, subtitle=subtitle, actions=[
            other,
            dbc.Button([icon('fa-solid fa-magnifying-glass', 'me-1'), 'Jobs of these proteins'],
                       href=search_href(f"{pid1} {pid2}"), color='secondary', outline=True, size='sm'),
        ])

    def pair_facts(row, analyzer=None):
        pid1, pid2 = row.get('pid1'), row.get('pid2')
        if analyzer is not None:
            len_a, len_b = analyzer.ChainLengths()
            length = f"{len_a:,} + {len_b:,}"
        else:
            length = _fmt(row.get('length'), 'int')
        items = [
            ('Protein A', dcc.Link(pid1, href=search_href(pid1)) if pid1 else '—'),
            ('Protein B', dcc.Link(pid2, href=search_href(pid2)) if pid2 else '—'),
            ('Status', status_cell(row.get('status'))),
            ('L', length), ('B', _fmt(row.get('number'), 'int')),
            ('Beff', _fmt(row.get('effnumber'), 'int')), ('Beff/L', _fmt(row.get('neffoverL'), 'f3')),
        ] + [(COUPLE_TITLES[col], _fmt(row.get(col), fmt)) for col, _, fmt in COUPLE_COLUMNS
             if col in ('pcontact', 'log_lr_raw', 'confidence_flag', 'high_precision_hit')]
        if analyzer is not None:
            items.append(('Score from', store.ScoreSource(row)))
        return card(None, dbc.Row([
            dbc.Col([html.Div(k, className='small text-body-secondary'),
                     html.Div(v, className='fw-semibold text-break')], xs=6, sm=4, md=3, xl=2)
            for k, v in items], class_name='g-3'))

    def top_pairs(name, analyzer, normalized, seqs, current=None):
        """The strongest inter-protein residue pairs; each links to its J matrix."""
        score_name = 'EVcomplex score' if normalized else 'Coupling score'
        try:
            top = analyzer.TopPairsTable(20, normalized=normalized)
        except (ValueError, DegenerateCouplingsError):
            top, score_name = analyzer.TopPairsTable(20), 'Coupling score'
        if top.empty:
            return html.Div(muted('No inter-protein scores.'), className='p-3')
        records, highlight = [], None
        for k, (rank, a, b, score) in enumerate(zip(top['rank'], top['res_a'], top['res_b'], top['score'])):
            a, b = int(a), int(b)
            url = pair_href(name, j=True, params={'i': f"A{a}", 'j': f"B{b}"})
            if current == (('A', a), ('B', b)):
                highlight = k
            records.append({
                '#': str(int(rank)),
                'Residue A': dcc.Link(_residue_text('A', a, seqs['A']), href=url,
                                      title='Show the J matrix of this residue pair'),
                'Residue B': dcc.Link(_residue_text('B', b, seqs['B']), href=url,
                                      title='Show the J matrix of this residue pair'),
                score_name: f"{float(score):.3f}",
            })
        return frame_table(pd.DataFrame(records, columns=['#', 'Residue A', 'Residue B', score_name]),
                           numeric={'#', score_name}, highlight=highlight)

    def radio_group(id_, options, value):
        return html.Div(dbc.RadioItems(
            id=id_, value=value, options=[{'label': label, 'value': v} for v, label in options],
            class_name='btn-group', input_class_name='btn-check',
            label_class_name='btn btn-outline-primary btn-sm', label_checked_class_name='active',
        ), className='mv-radio-group')

    def matrix_figure(name, analyzer, row, view, normalized):
        len_a, len_b = analyzer.ChainLengths()
        note = None
        try:
            block = analyzer.CouplingBlock(view, normalized=normalized)
        except (ValueError, DegenerateCouplingsError) as e:
            note = info(f"Showing raw scores: {e}")
            normalized = False
            block = analyzer.CouplingBlock(view, normalized=False)
        pooled = WebviewAnalyzer.PoolForDisplay(block, HEATMAP_MAX_CELLS)
        z = pooled['z'].astype(np.float32)     # sent as a typed array: half the bytes of float64
        finite = z[np.isfinite(z)]
        zmax = float(finite.max()) if finite.size and finite.max() > 0 else 1.0
        score_name = 'EVcomplex score' if normalized else 'Coupling score'
        fr, fc = pooled['factor']
        binned = fr > 1 or fc > 1
        if view == 'inter':
            hover = "A %{y} · B %{x}<br>" + score_name + " %{z:.3f}"
            xaxis = _axis(f"{row.get('pid2')} (chain B) residue")
            yaxis = _axis(f"{row.get('pid1')} (chain A) residue", autorange='reversed')
        else:
            hover = "position %{y} · %{x}<br>" + score_name + " %{z:.3f}"
            xaxis = _axis(f"Position in the pair alignment (chain B from {len_a + 1})")
            yaxis = _axis("Position in the pair alignment", autorange='reversed',
                          scaleanchor='x', scaleratio=1)
        if binned:
            hover += f"<br>highest of a {fr}×{fc} bin"
        # Counted on the whole matrix, not the bins: the strongest residue pairs.
        cut = WebviewAnalyzer.KthStrongestScore(block, HEATMAP_TOP_PAIRS, symmetric=view == 'full')
        scale = ScoreScale(zmax, cut)
        tickvals, ticktext = scale.Ticks()
        fig = go.Figure([
            go.Heatmap(z=z, x=[int(v) for v in pooled['x']], y=[int(v) for v in pooled['y']],
                       colorscale=scale.Colorscale(), zmin=0, zmax=zmax, showscale=False,
                       hovertemplate=hover + '<extra></extra>', hoverongaps=False),
            # The colour bar, drawn by a trace with no points: its axis is the ramp,
            # so the strongest pairs' share of the colours is also its share of the bar.
            go.Scatter(x=[None], y=[None], mode='markers', hoverinfo='skip', showlegend=False,
                       marker=dict(color=[0], colorscale=[[i / (len(SEQUENTIAL) - 1), c]
                                                          for i, c in enumerate(SEQUENTIAL)],
                                   cmin=0, cmax=1, showscale=True, colorbar=dict(
                                       title=dict(text=score_name, side='right', font=dict(color=INK_2)),
                                       tickmode='array', tickvals=tickvals, ticktext=ticktext,
                                       tickfont=dict(color=INK_2), outlinewidth=0, thickness=12))),
        ])
        if scale.cut is not None:
            legend = (f"Colours: the {HEATMAP_TOP_PAIRS} strongest residue pairs (scores "
                      f"{scale.Label(scale.cut)} to {scale.Label(scale.top)}) take the darker {HEATMAP_TOP_SHARE:.0%} of "
                      f"the scale, every other pair the lighter {1 - HEATMAP_TOP_SHARE:.0%}.")
        else:
            legend = None
        title = (f"{'Inter-protein block' if view == 'inter' else 'Full matrix'} · "
                 f"{block.shape[0]:,} × {block.shape[1]:,}"
                 + (f" (drawn as {z.shape[0]} × {z.shape[1]} bins)" if binned else '')
                 + ('; scores below 0 show as 0' if float(np.nanmin(block.to_numpy())) < 0 else ''))
        fig.update_layout(**_figure_layout(title=dict(text=title, font=dict(size=13, color=INK_2)),
                                           xaxis=xaxis, yaxis=yaxis))
        if view == 'full':
            edge = len_a + 0.5
            for shape in (dict(x0=edge, x1=edge, y0=0.5, y1=len_a + len_b + 0.5),
                          dict(y0=edge, y1=edge, x0=0.5, x1=len_a + len_b + 0.5)):
                fig.add_shape(type='line', line=dict(color=INK_2, width=1, dash='dot'), **shape)
        meta = {'name': name, 'view': view, 'normalized': normalized, 'factor': [fr, fc]}
        return fig, meta, note, normalized, legend

    def matrix_page(name, row, params):
        view = params.get('view') if params.get('view') in ('inter', 'full') else 'inter'
        scale = 'norm' if params.get('scale') == 'norm' else 'raw'
        header = pair_header(name, row, name, 'fa-solid fa-table-cells',
                             f"Coupling matrix of {row.get('pid1')} and {row.get('pid2')}",
                             dbc.Button([icon('fa-solid fa-border-all', 'me-1'), 'J matrix'],
                                        href=pair_href(name, j=True), color='primary', outline=True,
                                        size='sm'))
        analyzer, problem = load(name)
        if analyzer is None:
            return html.Div([header, pair_facts(row), error(problem)]), False
        seqs = {'A': store.QuerySequence(row.get('pid1')), 'B': store.QuerySequence(row.get('pid2'))}
        fig, meta, note, normalized, legend = matrix_figure(name, analyzer, row, view, scale == 'norm')
        controls = html.Div([
            radio_group('pair-view', (('inter', 'Inter-protein block'), ('full', 'Full matrix')), view),
            radio_group('pair-scale', (('raw', 'Coupling score'), ('norm', 'Normalised (EVcomplex)')), scale),
        ], className='d-flex flex-wrap gap-2')
        heatmap = card(controls, [
            note,
            dcc.Graph(id='pair-heatmap', figure=fig, config={'displaylogo': False},
                      style={'height': '620px'}),
            html.Div(([legend, ' '] if legend else []) + [
                "Click a cell to open the J matrix of its residue pair. Where the matrix is too "
                "large to draw cell by cell, each cell shows the highest score of its bin and a "
                "click opens that strongest residue pair."], className='form-text'),
            dcc.Store(id='heatmap-meta', data=meta),
        ])
        top = card([icon('fa-solid fa-ranking-star', 'me-2'), 'Top inter-protein residue pairs'],
                   top_pairs(name, analyzer, normalized, seqs), body_class='p-0 mv-scroll')
        return html.Div([header, pair_facts(row, analyzer),
                         dbc.Row([dbc.Col(heatmap, xl=8), dbc.Col(top, xl=4)])]), True

    @app.callback(Output('url', 'href', allow_duplicate=True),
                  Input('pair-view', 'value'), Input('pair-scale', 'value'),
                  State('url', 'pathname'), State('url', 'search'), prevent_initial_call=True)
    def pair_navigate(view, scale, pathname, search):
        params = _query(search)
        new = _clean(dict(params, view=view, scale=scale), PAIR_DEFAULTS)
        if new == _clean(params, PAIR_DEFAULTS):
            raise PreventUpdate
        return _url(pathname, new)

    @app.callback(Output('url', 'href', allow_duplicate=True),
                  Input('pair-heatmap', 'clickData'), State('heatmap-meta', 'data'),
                  prevent_initial_call=True)
    def heatmap_go(click, meta):
        if not click or not meta:
            raise PreventUpdate
        analyzer, _ = load(meta['name'])
        if analyzer is None:
            raise PreventUpdate
        point = click['points'][0]
        try:
            block = analyzer.CouplingBlock(meta['view'], normalized=meta['normalized'])
            r, c, _ = WebviewAnalyzer.StrongestCellInBin(block, int(point['y']), int(point['x']),
                                                         meta['factor'])
        except (KeyError, TypeError, ValueError, DegenerateCouplingsError):
            raise PreventUpdate
        if meta['view'] == 'inter':
            (ci, ri), (cj, rj) = ('A', int(r)), ('B', int(c))
        else:
            (ci, ri), (cj, rj) = analyzer.ChainResidue(r), analyzer.ChainResidue(c)
        return pair_href(meta['name'], j=True, params={'i': f"{ci}{ri}", 'j': f"{cj}{rj}"})

    # -- J matrix of a residue pair -----------------------------------------------
    def j_figure(name, analyzer, record, res_i, res_j, seqs):
        (chain_i, num_i), (chain_j, num_j) = res_i, res_j
        J = analyzer.ResiduePairJ(chain_i, num_i, chain_j, num_j, record)
        text_i = _residue_text(chain_i, num_i, seqs[chain_i])
        text_j = _residue_text(chain_j, num_j, seqs[chain_j])
        score = analyzer.ScoreAt(analyzer.GlobalIndex(chain_i, num_i), analyzer.GlobalIndex(chain_j, num_j))
        values = J.to_numpy(dtype=float)
        # A residue pair the project did not keep J for comes back all NaN: drawn as 0
        missing = np.isnan(values)
        notice = None
        if missing.all():
            notice = dbc.Alert([
                icon('fa-solid fa-circle-exclamation', 'me-2'), html.Strong('This may be an empty matrix. '),
                f"The J record of {name} holds no J for {text_i} and {text_j}: the project may keep J "
                "for only some residue pairs. The matrix below shows every value as 0.",
            ], color='warning', class_name='py-2', id='j-missing')
        elif missing.any():
            notice = dbc.Alert(f"{int(missing.sum())} of the {values.size} values are not stored and "
                               "are shown as 0.", color='warning', class_name='py-2', id='j-missing')
        values = np.where(missing, 0.0, values)
        bound = float(np.abs(values).max()) or 1.0
        fig = go.Figure(go.Heatmap(
            z=np.round(values, 4), x=list(J.columns), y=list(J.index),
            colorscale=DIVERGING, zmin=-bound, zmax=bound, zmid=0, xgap=1, ygap=1,
            hovertemplate=f"{text_i} = %{{y}} · {text_j} = %{{x}}<br>J %{{z:.3f}}<extra></extra>",
            colorbar=dict(title=dict(text='J', side='top', font=dict(color=INK_2)),
                          tickfont=dict(color=INK_2), outlinewidth=0, thickness=12),
        ))
        aa_i = (_query_residue(seqs[chain_i], num_i) or '').upper()
        aa_j = (_query_residue(seqs[chain_j], num_j) or '').upper()
        marked = bool(aa_i and aa_j and aa_i in J.index and aa_j in J.columns)
        if marked:
            fig.add_trace(go.Scatter(
                x=[aa_j], y=[aa_i], mode='markers', showlegend=False,
                marker=dict(symbol='square-open', size=22, color=INK, line=dict(width=2)),
                hovertemplate='The query sequence pair<extra></extra>'))
        fig.update_layout(**_figure_layout(
            title=dict(text=f"J({text_i}, {text_j})" + (' · not stored' if missing.all() else ''),
                       font=dict(size=13, color=INK_2)),
            xaxis=_axis(f"State of residue {text_j}", type='category', ticks=''),
            yaxis=_axis(f"State of residue {text_i}", type='category', autorange='reversed',
                        scaleanchor='x', scaleratio=1, ticks='')))
        norm = 'not stored' if missing.all() else f"{j_block_norm(values):.3f}"
        caption = html.Div(
            f"Coupling score {score:.3f} · Frobenius norm without gaps {norm}"
            + (" · outlined: the residues of the query sequences" if marked else ''),
            id='j-caption', className='small text-body-secondary')
        return fig, caption, notice

    def residue_field(label, suffix, value):
        chain, number = value if value else ('A' if suffix == 'i' else 'B', None)
        return dbc.Col([
            dbc.Label(label, html_for=f"j-res-{suffix}", class_name='small mb-1'),
            dbc.InputGroup([
                dbc.Select(id=f"j-chain-{suffix}", value=chain, style={'maxWidth': '4.5rem'},
                           options=[{'label': c, 'value': c} for c in 'AB']),
                dbc.Input(id=f"j-res-{suffix}", type='number', min=1, step=1, value=number,
                          placeholder='residue'),
            ], size='sm'),
        ], xs=6, md=4)

    def j_page(name, row, params):
        pid1, pid2 = row.get('pid1'), row.get('pid2')
        header = pair_header(name, row, f"J matrix · {name}", 'fa-solid fa-border-all',
                             f"Couplings between the amino-acid states of two residues of {pid1} and {pid2}",
                             dbc.Button([icon('fa-solid fa-table-cells', 'me-1'), 'Coupling matrix'],
                                        href=pair_href(name), color='primary', outline=True, size='sm'))
        analyzer, problem = load(name)
        if analyzer is None:
            return html.Div([header, error(problem)]), False
        # Not kept: a message rather than a matrix. Not cached, so a J shard copied
        # here later shows on the next visit.
        try:
            record = store.JRecord(row)
        except JNotAvailable as e:
            return html.Div([header, info(str(e))], id='j-unavailable'), False
        except (OSError, ValueError) as e:
            return html.Div([header, error(f"The J matrices of {name} cannot be read: {e}")]), False
        seqs = {'A': store.QuerySequence(pid1), 'B': store.QuerySequence(pid2)}
        len_a, len_b = analyzer.ChainLengths()

        # The residues named in the URL, or else the strongest inter-protein pair
        res_i, res_j = _parse_residue(params.get('i')), _parse_residue(params.get('j'))
        problem = None
        if 'i' not in params and 'j' not in params:
            top = analyzer.TopPairsTable(1)
            if not top.empty:
                res_i, res_j = ('A', int(top['res_a'].iloc[0])), ('B', int(top['res_b'].iloc[0]))
        elif res_i is None or res_j is None:
            problem = "Name both residues by chain and number, e.g. A12 and B7."
        shown = []
        if problem is None and res_i and res_j:
            try:
                fig, caption, notice = j_figure(name, analyzer, record, res_i, res_j, seqs)
                shown = [notice, caption, dcc.Graph(id='j-heatmap', figure=fig, config={'displaylogo': False},
                                            style={'height': '560px', 'maxWidth': '640px'})]
            except ValueError as e:
                problem = str(e)
        form = dbc.Row([
            residue_field('Residue i', 'i', res_i),
            residue_field('Residue j', 'j', res_j),
            dbc.Col(dbc.Button([icon('fa-solid fa-eye', 'me-1'), 'Show'], id='j-show', color='primary',
                               size='sm', n_clicks=0), xs=12, md=4, class_name='d-flex align-items-end'),
        ], class_name='g-2 align-items-end')
        chains = html.Div(f"Chain A is {pid1} ({len_a:,} residues), chain B is {pid2} ({len_b:,} residues).",
                          className='form-text mb-3')
        matrix = card([icon('fa-solid fa-border-all', 'me-2'), 'Residue pair'],
                      [form, chains, html.Div(error(problem), id='j-message'), *shown])
        top = card([icon('fa-solid fa-ranking-star', 'me-2'), 'Strongest inter-protein pairs'],
                   top_pairs(name, analyzer, False, seqs, current=(res_i, res_j)),
                   body_class='p-0 mv-scroll')
        return html.Div([header, dbc.Row([dbc.Col(matrix, xl=7), dbc.Col(top, xl=5)])]), True

    @app.callback(Output('url', 'href', allow_duplicate=True),
                  Input('j-show', 'n_clicks'), Input('j-res-i', 'n_submit'), Input('j-res-j', 'n_submit'),
                  State('j-chain-i', 'value'), State('j-res-i', 'value'),
                  State('j-chain-j', 'value'), State('j-res-j', 'value'),
                  State('url', 'pathname'), State('url', 'search'), prevent_initial_call=True)
    def j_navigate(clicks, submit_i, submit_j, chain_i, res_i, chain_j, res_j, pathname, search):
        if not (clicks or submit_i or submit_j):    # rendered, not clicked
            raise PreventUpdate
        if _int(res_i) is None or _int(res_j) is None:
            raise PreventUpdate
        params = {'i': f"{chain_i}{_int(res_i)}", 'j': f"{chain_j}{_int(res_j)}"}
        if _query(search) == params:
            raise PreventUpdate
        return _url(pathname, params)

    return app


def serve(project_config, workdir=None, system_config=None, host='127.0.0.1', port=8050, debug=False):
    """Load the project and run the web server until interrupted."""
    cfg = load_webview_config(project_config, workdir=workdir, system_config=system_config)
    store = ProjectStore(cfg)
    app = create_app(store)
    # so the first finished-jobs page or search does not wait for the listings
    threading.Thread(target=store.ReadListings, daemon=True, name='massivora-webview-listings').start()
    print(f"massivora webview: {store.name} from {store.db_path}")
    print(f"massivora webview: open http://{host}:{port}/ (Ctrl+C to stop)")
    if host not in ('127.0.0.1', 'localhost', '::1'):
        print("massivora webview: the server has no login; anyone who can reach "
              f"{host}:{port} can browse this project")
    app.run(host=host, port=int(port), debug=debug)
    return 0
