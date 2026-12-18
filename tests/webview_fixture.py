"""A small massivora project on disk, for the webview tests.

Four proteins (one with a hyphenated isoform ID), the six pairs among them in
every state the views have to handle: scores in an msv shard, a score in an
older-pipeline zarr store, and pairs that are failed, running or waiting. Two
pairs keep J in a J shard: P1-P2 for three residue pairs, P1-P3 for all. The
config names a project path that does not exist, as a project copied from the
machine that computed it would.
"""
import os
import time
import zlib
from itertools import combinations

import numpy as np
import yaml
import zarr

from massivora.db import STATUS, compute_file_hash, create_job_db, connect_db, get_hashed_file_path
from massivora.utils import ShardWriter, pack_j_record, saved_columns_to_bitmask

ALPHABET = '-ACDEFGHIKLMNPQRSTVWY'
LENGTHS = {'P1': 12, 'P2': 8, 'P3': 10, 'Q9-2': 6}
SEQUENCES = {'P1': 'MKVLAAGHEWRT', 'P2': 'MSTRKLLD', 'P3': 'MAGHEKKLVY', 'Q9-2': 'MPPQRS'}
#: retained columns, 0-based per monomer: P1 drops its first, P2 its last
SAVED = {'P1': list(range(1, 12)), 'P2': list(range(0, 7)), 'P3': list(range(10)), 'Q9-2': list(range(6))}
OLD_ROOT = '/nonexistent/cluster/scratch/demo'
#: The strong inter-protein coupling planted in P1-P2: A residue 3, B residue 5
PLANTED = (3, 5, 2.5)
#: Residue pairs (0-based positions of the score matrix) P1-P2 keeps J for: the
#: planted pair, a pair in P1, and one given as (j, i). P1-P3 keeps every pair.
J_KEPT = {'P1-P2': [(PLANTED[0] - 1, LENGTHS['P1'] + PLANTED[1] - 1), (0, 5), (18, 4)]}


def j_block(name, i, j):
    """The J block the fixture stores for positions `i`, `j` of a pair, as given."""
    rng = np.random.default_rng(zlib.crc32(f"{name}:{i}:{j}".encode()))
    return (rng.standard_normal((21, 21)) * 0.1).astype(np.float16)


def encode(seq):
    return np.array([ALPHABET.index(c) for c in seq], dtype=np.int8)


def pair_matrix(len_a, len_b, seed, planted=None):
    rng = np.random.default_rng(seed)
    n = len_a + len_b
    m = (rng.standard_normal((n, n)) * 0.1).astype(np.float32)
    m = np.triu(m) + np.triu(m, 1).T
    if planted is not None:
        ra, rb, value = planted
        i, j = ra - 1, len_a + rb - 1
        m[i, j] = m[j, i] = value
    return m.astype(np.float16)


def write_monomer(path, pid):
    rng = np.random.default_rng(len(pid))
    rows = np.vstack([encode(SEQUENCES[pid]),
                      rng.integers(-20, 21, (4, LENGTHS[pid])).astype(np.int8)])
    grp = zarr.open_group(path, mode='w')
    arr = grp.create_array('align', shape=rows.shape, dtype='int8')
    arr[:] = rows
    arr.attrs.update({'saved_columns': [SAVED[pid]], 'lengthes': [LENGTHS[pid]]})


def write_pair_zarr(path, pid1, pid2, matrix, beff):
    grp = zarr.open_group(path, mode='w')
    align = grp.create_array('align', shape=(3, matrix.shape[0]), dtype='int8')
    align[:] = 0
    align.attrs.update({'saved_columns': [SAVED[pid1], SAVED[pid2]],
                        'lengthes': [LENGTHS[pid1], LENGTHS[pid2]], 'Beff': beff})
    couplings = grp.create_array('couplings', shape=matrix.shape, dtype='float16')
    couplings[:] = matrix


def build_project(root):
    """Build the project under `root`; return the path of its config."""
    root = str(root)
    cfg = {
        'project': {'name': 'demo', 'project_path': root,
                    'proteins_list': os.path.join(root, 'proteins.txt')},
        'paths': {'monomers': 'msa', 'couplings': 'ecs'},
        'database': {'backend': 'sqlite', 'filename': 'job_db.sqlite3', 'shared_filesystem': False},
        'couple': {'method': 'plm'},
    }
    os.makedirs(os.path.join(root, 'msa'))
    os.makedirs(os.path.join(root, 'ecs'))
    create_job_db(cfg)

    for pid in LENGTHS:
        write_monomer(os.path.join(root, 'msa', pid), pid)

    conn = connect_db(cfg)
    cur = conn.cursor()
    for pid, length in LENGTHS.items():
        status = None if pid == 'Q9-2' else STATUS['DONE']
        cur.execute("INSERT INTO alignments (pid, length, align_nseqs, filtered_nseqs, status) "
                    "VALUES (?, ?, ?, ?, ?)", (pid, length, 100, 5, status))

    states = {'P1-P2': 'DONE', 'P1-P3': 'DONE', 'P2-P3': 'DONE', 'P1-Q9-2': 'FAILED',
              'P2-Q9-2': 'RUNNING', 'P3-Q9-2': 'NOOPT'}
    # log LR, pcontact, detector hit, confident
    scores = {'P1-P2': (5.0, 0.7, 1, 1), 'P1-P3': (1.0, 0.01, 0, 0), 'P2-P3': (0.5, 0.005, 0, 1)}
    j_shard = open(os.path.join(root, 'ecs', 'couplings_J_000.msv'), 'wb')
    with ShardWriter(os.path.join(root, 'ecs'), 'couplings') as writer, j_shard:
        for seed, (pid1, pid2) in enumerate(combinations(LENGTHS, 2)):
            name = f"{pid1}-{pid2}"
            status = states[name]
            cur.execute("INSERT INTO couplings (name, pid1, pid2, status) VALUES (?, ?, ?, ?)",
                        (name, pid1, pid2, STATUS[status]))
            if status != 'DONE':
                continue
            la, lb = LENGTHS[pid1], LENGTHS[pid2]
            matrix = pair_matrix(la, lb, seed, PLANTED if name == 'P1-P2' else None)
            log_lr, pcontact, hit, confident = scores[name]
            common = dict(length=la + lb, number=40, effnumber=50, neffoverL=50 / (la + lb),
                          log_lr_raw=log_lr, pcontact=pcontact, high_precision_hit=hit,
                          confidence_flag=confident)
            if name == 'P2-P3':
                # the older pipeline: the score stays in the pair's zarr store
                file_hash = compute_file_hash(name)
                path, _ = get_hashed_file_path(name, file_hash, os.path.join(root, 'ecs'))
                write_pair_zarr(path, pid1, pid2, matrix, beff=50.0)
                common['file_hash'] = file_hash
            else:
                bitmask = saved_columns_to_bitmask([SAVED[pid1], SAVED[pid2]], [la, lb])
                file_id, offset, length = writer.append(name, matrix, bitmask)
                common.update(score_file_id=file_id, score_offset=offset, score_len=length,
                              file_hash=compute_file_hash(name))
                pairs = J_KEPT.get(name) or list(combinations(range(la + lb), 2))
                record = pack_j_record(name, la + lb, pairs, [j_block(name, i, j) for i, j in pairs],
                                       bitmask)
                common.update(J_file_id=0, J_offset=j_shard.tell(), J_len=len(record))
                j_shard.write(record)
            sets = ', '.join(f"{k} = ?" for k in common)
            cur.execute(f"UPDATE couplings SET {sets} WHERE name = ?", (*common.values(), name))
    cur.execute("UPDATE couplings SET job_id = 'job7', claimed_at = ? WHERE name = 'P2-Q9-2'",
                (time.time() - 100,))
    conn.commit()
    conn.close()

    # As if copied from the cluster: the config still names the old location
    cfg['project']['project_path'] = OLD_ROOT
    cfg['project']['proteins_list'] = OLD_ROOT + '/proteins.txt'
    config_path = os.path.join(root, 'demo.yml')
    with open(config_path, 'w') as f:
        yaml.safe_dump(cfg, f)
    with open(os.path.join(root, 'system.yml'), 'w') as f:
        f.write('# empty system config\n')
    return config_path
