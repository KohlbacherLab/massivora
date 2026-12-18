# Massivora

A superfast pipeline for proteome-wide evolutionary coupling screens — a scalable
framework for massive sequence co-evolution analysis.

Massivora ships a native (C++/optional CUDA) core built on **NLopt** and **Eigen**,
exposed to Python via pybind11. GPU acceleration (via **CuPy**) is **optional**; its
L-BFGS optimiser is the **[flash-lbfgs](https://github.com/okohlbacher/flash-lbfgs)** library.

---

## Installation

There are multiple ways to install this package. But the conda installation is recommended.

### 1. Conda (recommended)

Conda is the primary, most convenient path:

- CPU only:

```bash
# use -n to customize the environment name
conda env create -f environment.yml
conda activate massivora

pip install . --no-build-isolation
```

- With CUDA compatible GPU available:

```bash
# use -n to customize the environment name
conda env create -f environment.yml
conda activate massivora

conda install -c conda-forge cupy
pip install . --no-build-isolation
```

The CUDA backend is enabled **automatically** when a CUDA compiler (`nvcc`) is
on `PATH` — no extra flag needed. Force it on/off with
`-C cmake.define.ENABLE_CUDA=ON` / `=OFF`.

The CUDA backend needs [flash-lbfgs](https://github.com/okohlbacher/flash-lbfgs).
The build uses an installed copy if CMake finds one (for example one installed
into the conda environment with `cmake --install`), and otherwise downloads and
builds it as part of massivora, which needs `git` and network access. To build
against a local checkout instead, add
`-C cmake.define.FETCHCONTENT_SOURCE_DIR_FLASH_LBFGS=/path/to/flash-lbfgs`.

### 2. pip

Dependencies: `eigen`, `nlopt`, an **ILP64 BLAS/LAPACK**, and for the CUDA backend
`flash-lbfgs`. Eigen, NLopt and flash-lbfgs are fetched and built automatically if they
are missing; the BLAS is **not**, so
install `openblas-ilp64` first — the build stops with instructions if it cannot find one.

If you wish to use the analysis module of massivora, you also need to install `openstructure` manually.

- CPU only:

```bash
pip install .
```

- With CUDA GPU available:

Note that you have to determine your CUDA toolkit version here. If you have CUDA 12 installed, for example, use `[cuda12]` in the install command:

```bash
pip install ".[cuda12]"
```

The `[cuda12]` extra installs the matching CuPy wheel, and the CUDA backend is
built **automatically** because `nvcc` is detected — you no longer need to pass
`-C cmake.define.ENABLE_CUDA=ON`. (Force the build on/off with that flag set to
`ON`/`OFF` if you want to override the auto-detection.)

### 3. Docker (production)

Two images are provided.

**GPU image** (CUDA-enabled):

```bash
docker build -t massivora:gpu .
docker run --rm --gpus all massivora:gpu massivora --help
```

**CPU-only image** (smaller, no CUDA/CuPy):

```bash
docker build -f Dockerfile.cpu -t massivora:cpu .
docker run --rm massivora:cpu massivora --help
```

## Verifying the installation

Almost all of the GaussDCA runtime is the covariance inverse, and it is the only
part that scales with `couple.gauss_threads`. That inverse goes through LAPACK
(`?potrf`/`?potri`), so it is worth confirming the build found one:

```bash
python -c "import massivora, os, subprocess; \
  subprocess.run([os.path.join(os.path.dirname(massivora.__file__), 'bin', 'gauss_infer'), '--info'])"
```

```
cov_bytes=4
blas_int_bytes=8
ilp64=1
```

* **`ilp64=1`** is what you want, and it is the only value a successful build
  can produce — the configure step runs the check described below and fails
  outright otherwise. Seeing it here confirms the installed binary is the one
  that build produced.
* **`cov_bytes=4`** is the covariance scalar — the default single-precision
  factorisation. `8` means the build used
  `-C cmake.define.MASSIVORA_DOUBLE_PRECISION=ON`, which doubles the memory each
  pair needs (measured at N=2320: 4.43 GiB against 8.53 GiB) for accuracy well
  below what the stored float16 scores resolve.

  Note this is the *floating-point* scalar and is independent of `ilp64`, which
  is the *integer* width of LAPACK's arguments. ILP64 is what lifts the
  2317-column cap, and it does so at either precision.

## System configuration

Machine/cluster-specific settings live in a **system config** at `~/.massivora.yml`.
It is created automatically (from a bundled default) the first time you run
massivora after installation, and is read from there afterwards. Edit it with:

```sh
massivora sysconf
```

This opens `~/.massivora.yml` in your editor (`$VISUAL`/`$EDITOR`, falling back to
`vi`), creating it from the bundled default if it doesn't exist yet.

When submitting to SLURM, massivora automatically uses the python/conda environment that is **currently activated** when you submit the job (`CONDA_PREFIX`), so just `conda activate` your env before running `massivora batch ...`.

For a detailed description of the fields in the system configuration file, see the documentation.

## Usage

### Pairwise coupling calculation

Prepare all the Uniprot ID of your proteins and put them into a text file, one protein per line. Then create a new project with this command:

```sh
massivora new <project_name>
```

Then you will have a config file `project_name.yml` under the directory `project_name`. Put your list of proteins to `project_name/data/proteins.txt`. You may change this path in the yml file.

Massivora relies on `JackHMMER` to do homologue search, you need to manually specify the `jackhmmer_binary` and the search `database` in the project configuration yml file under `align` section.

After the configure is done, run this command to run homologue search for proteins on the local machine:

```sh
massivora run align project_name.yml
```

If you are running Massivora on a SLURM cluster, use the `batch` command:

```sh
massivora batch align project_name.yml
```

Massivora will start to run the alignment for each protein in your text file, and create a cronjob to monitor the status. After the job has been finished, or failed too many times, the cronjob will be removed.

When homologue search has been finished, run this command to perform the pairwise coupling calculation:

```sh
massivora run couple project_name.yml
```

Same as homologue search, you can also use `batch` to run Massivora on SLURM cluster:

```sh
massivora batch couple project_name.yml
```
### Viewing the results in a browser

`massivora webview` starts a local web server for a project. It needs [Dash](https://dash.plotly.com), [Dash Bootstrap Components](https://dash-bootstrap-components.opensource.faculty.ai) and [Flask-Caching](https://flask-caching.readthedocs.io) (`pip install 'massivora[web]'`, or `conda install -c conda-forge dash dash-bootstrap-components flask-caching`):

```sh
massivora webview project_name.yml
```

Then open http://127.0.0.1:8050/. The server only reads: it opens the job database read-only, so it is safe to run while the project is still computing. Each page has its own address, which keeps the page's sort, filters and selection, so a view can be bookmarked or shared:

| Page | Address | What it shows |
|---|---|---|
| Status | `/status` | The share of finished jobs in each stage (done, failed or skipped), the jobs in each status, and the jobs that are running. The page says when the jobs were counted; reload it to update. |
| Finished jobs | `/jobs/couplings`, `/jobs/alignments` | The done, failed or skipped jobs of either stage. Click a column header to sort, and type a page number to jump to it. Coupling jobs show P contact, Raw loglr, Confident and High Precision Hit, and can be filtered by a minimum P contact or Beff/L, to confident rows, or to high precision hits. The page remembers its sort, filters, page and scroll position, so the sidebar link brings you back to the same view after you look at a pair. |
| Search | `/search?q=P0A7L0+P0A7K2` | Coupling and alignment jobs, listed separately, by job name or protein ID. One protein ID lists its alignment and every pair it belongs to. Two or more IDs list the pairs among them, in either order, so two IDs find their pair. A pair name written the other way round (`B-A`) also finds the job. A word that is not an ID is matched loosely, and the page says how: in any case, as a UniProt entry name without the species (`ScoA` finds `SCOA_HELPY`, `O25952` finds `O25952_HELPY`), as the start or part of IDs (`sco` finds `SCOA_HELPY` and `SCOB_HELPY`), or as an ID one or two typing slips away (`SCAO`). Such a word may stand for several proteins; with several words, the pairs listed join the proteins of two different words, so `sco ureg` lists ScoA-UreG and ScoB-UreG but not ScoA-ScoB. |
| Coupling matrix | `/pair/<job name>` | A pair's coupling matrix, either the inter-protein block or the full matrix, as raw or EVcomplex-normalised scores, with its top residue pairs. The strongest residue pairs of the matrix (`HEATMAP_TOP_PAIRS` in `webserver.py`) take the darker 80% of the colour scale and every other pair the lighter 20%, so the top pairs can be told apart; the colour bar is drawn the same way. |
| J matrix | `/pair/<job name>/j?i=A12&j=B7` | The J matrix of one residue pair. Click a cell of the coupling matrix or a top pair to open it. It is read from the pair's J record in the `<couplings table>_J_NNN.msv` shards beside the score shards, which the `J_file_id`, `J_offset` and `J_len` columns point at. A pair without a J record (storing J is off, or its shard is not there) gets a message instead. When the record keeps no J for the residue pair, the page warns that the matrix may be empty and draws it with every value as 0. |

The server reads the columns that the status, finished-jobs and search pages count, sort and filter on into memory when it starts (about 80 MB and a few seconds for 1.2 million pairs), so those pages need no scan of the database; a page opened in the first seconds waits for this. While a project is still computing, it reads them again at most once a minute when the database has changed: in the background for the finished-jobs and search pages, which show when their list was read, while a reload of the status page waits the few seconds for the new count. The server also keeps the last 200 pair pages and search results it drew in memory, so going back to one is immediate. A pair whose row in the job database changes, for example when it is rescored, is drawn again, and so is a search once the list is read again. Restarting the server empties the cache. The browser loads Bootstrap and Font Awesome from their CDNs, so the machine you browse from needs internet access. On a screen 1600 pixels wide or more, the navigation sits on the left; on a laptop it starts collapsed, and the button at the top left shows or hides it.

If you copied the results to another machine, give the project directory there with `--workdir`. It replaces `project.project_path` from the config, and the database and result paths are moved with it. Without `--workdir`, the directory of the config file is used whenever the configured path does not exist.

```sh
massivora webview project_name.yml --workdir /data/copies/project_name --port 8050
```

By default the server listens on this machine only (`--host 127.0.0.1`). It has no login, so to reach it from a cluster, use an SSH tunnel (`ssh -L 8050:localhost:8050 <login-node>`) rather than `--host 0.0.0.0`.
